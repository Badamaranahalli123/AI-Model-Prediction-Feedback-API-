from fastapi import APIRouter, HTTPException, status, Depends, BackgroundTasks
from typing import Optional, List
from datetime import datetime
import uuid
import json
import httpx
import os

from database import db
from models import RetrainingTrigger, RetrainingJobResponse, RetrainingStatus
from auth import get_current_user
import logging

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/retraining", tags=["Retraining"])

RETRAINING_WEBHOOK_URL = os.getenv("RETRAINING_WEBHOOK_URL")
RETRAINING_WEBHOOK_SECRET = os.getenv("RETRAINING_WEBHOOK_SECRET")
MIN_SAMPLES = int(os.getenv("MIN_SAMPLES_FOR_RETRAINING", "500"))
ACCURACY_THRESHOLD = float(os.getenv("ACCURACY_THRESHOLD_FOR_RETRAINING", "0.85"))

@router.post("/trigger", status_code=status.HTTP_202_ACCEPTED)
async def trigger_retraining(
    trigger: RetrainingTrigger,
    background_tasks: BackgroundTasks,
    current_user: dict = Depends(get_current_user)
):
    """
    Trigger a retraining job for a model.
    Can be manual or automatic based on performance degradation.
    """
    tenant_id = current_user["tenant_id"]
    user_id = current_user["user_id"]
    
    # Verify model exists
    async with db.acquire() as conn:
        model_exists = await conn.fetchval("""
            SELECT 1 FROM model_registry 
            WHERE model_id = $1 AND tenant_id = $2
        """, trigger.model_id, tenant_id)
        
        if not model_exists:
            raise HTTPException(404, f"Model {trigger.model_id} not found")
        
        # Check if retraining already in progress
        existing = await conn.fetchrow("""
            SELECT job_id, status FROM retraining_jobs
            WHERE model_id = $1 AND old_version = $2 
              AND status IN ('pending', 'running')
            ORDER BY created_at DESC LIMIT 1
        """, trigger.model_id, trigger.current_version)
        
        if existing:
            raise HTTPException(409, f"Retraining already in progress: {existing['job_id']}")
        
        # Get feedback samples count if not provided
        samples_count = trigger.samples_count
        if not samples_count:
            samples_count = await conn.fetchval("""
                SELECT COUNT(*)
                FROM feedback f
                JOIN predictions p ON f.prediction_id = p.id
                WHERE p.model_id = $1 
                  AND p.model_version = $2
                  AND f.processed_for_retraining = FALSE
            """, trigger.model_id, trigger.current_version)
        
        # Create retraining job
        job_id = str(uuid.uuid4())
        await conn.execute("""
            INSERT INTO retraining_jobs 
            (job_id, tenant_id, model_id, old_version, status, 
             samples_count, triggered_by, metadata)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
        """, job_id, tenant_id, trigger.model_id, trigger.current_version,
           RetrainingStatus.PENDING.value, samples_count, user_id,
           json.dumps({"reason": trigger.reason, "manual_trigger": True}))
    
    # Start retraining in background
    background_tasks.add_task(
        execute_retraining_pipeline,
        job_id,
        tenant_id,
        trigger.model_id,
        trigger.current_version
    )
    
    return {
        "status": "retraining_triggered",
        "job_id": job_id,
        "samples_count": samples_count,
        "message": f"Retraining started with {samples_count} samples"
    }

@router.get("/check-auto")
async def check_auto_retraining(
    background_tasks: BackgroundTasks,
    current_user: dict = Depends(get_current_user)
):
    """
    Check all models and auto-trigger retraining if:
    1. Enough feedback samples accumulated (>= MIN_SAMPLES)
    2. Accuracy dropped below threshold
    """
    tenant_id = current_user["tenant_id"]
    
    async with db.acquire() as conn:
        # Find models needing retraining
        models_to_retrain = await conn.fetch("""
            WITH model_feedback AS (
                SELECT 
                    p.model_id,
                    p.model_version,
                    COUNT(f.id) as feedback_count,
                    AVG(CASE 
                        WHEN f.feedback_type = 'correct' THEN 1.0
                        ELSE 0.0 
                    END) as accuracy
                FROM predictions p
                JOIN feedback f ON p.id = f.prediction_id
                WHERE p.tenant_id = $1
                  AND f.processed_for_retraining = FALSE
                GROUP BY p.model_id, p.model_version
                HAVING COUNT(f.id) >= $2
            )
            SELECT model_id, model_version, feedback_count, accuracy
            FROM model_feedback
            WHERE accuracy < $3 OR accuracy IS NULL
        """, tenant_id, MIN_SAMPLES, ACCURACY_THRESHOLD)
        
        triggered = []
        for model in models_to_retrain:
            # Check if already retraining
            existing = await conn.fetchval("""
                SELECT 1 FROM retraining_jobs
                WHERE model_id = $1 AND old_version = $2
                  AND status IN ('pending', 'running')
            """, model["model_id"], model["model_version"])
            
            if not existing:
                job_id = str(uuid.uuid4())
                await conn.execute("""
                    INSERT INTO retraining_jobs 
                    (job_id, tenant_id, model_id, old_version, status, 
                     samples_count, metadata)
                    VALUES ($1, $2, $3, $4, $5, $6, $7)
                """, job_id, tenant_id, model["model_id"], model["model_version"],
                   RetrainingStatus.PENDING.value, model["feedback_count"],
                   json.dumps({"reason": "auto_triggered", "accuracy": model["accuracy"]}))
                
                background_tasks.add_task(
                    execute_retraining_pipeline,
                    job_id,
                    tenant_id,
                    model["model_id"],
                    model["model_version"]
                )
                triggered.append({
                    "model_id": model["model_id"],
                    "job_id": job_id,
                    "reason": f"Accuracy {model['accuracy']:.2f} below threshold"
                })
    
    return {
        "checked_models": len(models_to_retrain),
        "triggered": triggered
    }

async def execute_retraining_pipeline(
    job_id: str,
    tenant_id: int,
    model_id: str,
    old_version: str
):
    """
    Execute the actual retraining pipeline.
    Calls external ML service via webhook.
    """
    async with db.acquire() as conn:
        # Mark as running
        await conn.execute("""
            UPDATE retraining_jobs 
            SET status = 'running', started_at = NOW()
            WHERE job_id = $1
        """, job_id)
        
        # Get all unprocessed feedback for this model
        feedback_data = await conn.fetch("""
            SELECT 
                p.input_data,
                p.output_data as predicted_output,
                f.corrected_output,
                f.feedback_type
            FROM feedback f
            JOIN predictions p ON f.prediction_id = p.id
            WHERE p.model_id = $1 
              AND p.tenant_id = $2
              AND f.processed_for_retraining = FALSE
            LIMIT 10000
        """, model_id, tenant_id)
    
    if not feedback_data:
        await update_job_status(job_id, RetrainingStatus.FAILED, "No feedback data available")
        return
    
    # Call external retraining webhook
    try:
        async with httpx.AsyncClient(timeout=300.0) as client:
            response = await client.post(
                RETRAINING_WEBHOOK_URL,
                json={
                    "model_id": model_id,
                    "old_version": old_version,
                    "samples": [dict(row) for row in feedback_data],
                    "webhook_secret": RETRAINING_WEBHOOK_SECRET
                },
                headers={"Content-Type": "application/json"}
            )
            response.raise_for_status()
            result = response.json()
        
        new_version = result.get("new_version", f"{old_version}.{int(datetime.utcnow().timestamp())}")
        new_accuracy = result.get("accuracy")
        
        # Update job as completed
        await update_job_status(
            job_id, 
            RetrainingStatus.COMPLETED, 
            new_version=new_version,
            new_accuracy=new_accuracy
        )
        
        # Mark all processed feedback
        await mark_batch_processed(tenant_id, model_id, old_version)
        
        # Register the new model version
        await register_new_model_version(tenant_id, model_id, new_version, result)
        
        logger.info(f"Retraining completed for {model_id}: {old_version} -> {new_version}")
        
    except Exception as e:
        logger.error(f"Retraining failed for {job_id}: {e}")
        await update_job_status(job_id, RetrainingStatus.FAILED, str(e))

async def update_job_status(
    job_id: str, 
    status: RetrainingStatus, 
    error: str = None,
    new_version: str = None,
    new_accuracy: float = None
):
    """Update retraining job status"""
    async with db.acquire() as conn:
        await conn.execute("""
            UPDATE retraining_jobs 
            SET status = $1, completed_at = NOW(),
                new_version = COALESCE($2, new_version),
                new_accuracy = COALESCE($3, new_accuracy),
                error_message = $4
            WHERE job_id = $5
        """, status.value, new_version, new_accuracy, error, job_id)

async def mark_batch_processed(tenant_id: int, model_id: str, old_version: str):
    """Mark all feedback as processed after successful retraining"""
    async with db.acquire() as conn:
        await conn.execute("""
            UPDATE feedback f
            SET processed_for_retraining = TRUE, processed_at = NOW()
            FROM predictions p
            WHERE f.prediction_id = p.id
              AND p.model_id = $1
              AND p.model_version = $2
              AND p.tenant_id = $3
              AND f.processed_for_retraining = FALSE
        """, model_id, old_version, tenant_id)

async def register_new_model_version(tenant_id: int, model_id: str, new_version: str, result: dict):
    """Register the newly trained model in the registry"""
    async with db.acquire() as conn:
        # Get existing model info
        existing = await conn.fetchrow("""
            SELECT model_name, model_type, input_schema, output_schema
            FROM model_registry
            WHERE model_id = $1 AND tenant_id = $2
            ORDER BY created_at DESC
            LIMIT 1
        """, model_id, tenant_id)
        
        if existing:
            await conn.execute("""
                INSERT INTO model_registry 
                (model_id, model_version, tenant_id, model_name, model_type,
                 input_schema, output_schema, is_production)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
            """, model_id, new_version, tenant_id, existing["model_name"],
               existing["model_type"], existing["input_schema"], 
               existing["output_schema"], False)

@router.get("/jobs", response_model=List[RetrainingJobResponse])
async def list_retraining_jobs(
    model_id: Optional[str] = None,
    limit: int = 50,
    current_user: dict = Depends(get_current_user)
):
    """List retraining jobs"""
    tenant_id = current_user["tenant_id"]
    
    query = """
        SELECT job_id, model_id, old_version, new_version, status,
               samples_count, new_accuracy, created_at, completed_at
        FROM retraining_jobs
        WHERE tenant_id = $1
    """
    params = [tenant_id]
    param_idx = 2
    
    if model_id:
        query += f" AND model_id = ${param_idx}"
        params.append(model_id)
        param_idx += 1
    
    query += f" ORDER BY created_at DESC LIMIT ${param_idx}"
    params.append(limit)
    
    async with db.acquire() as conn:
        rows = await conn.fetch(query, *params)
    
    return [RetrainingJobResponse(
        job_id=str(row["job_id"]),
        model_id=row["model_id"],
        old_version=row["old_version"],
        new_version=row["new_version"],
        status=row["status"],
        samples_count=row["samples_count"],
        new_accuracy=row["new_accuracy"],
        created_at=row["created_at"],
        completed_at=row["completed_at"]
    ) for row in rows]

@router.get("/jobs/{job_id}", response_model=RetrainingJobResponse)
async def get_retraining_job(
    job_id: str,
    current_user: dict = Depends(get_current_user)
):
    """Get specific retraining job"""
    tenant_id = current_user["tenant_id"]
    
    async with db.acquire() as conn:
        row = await conn.fetchrow("""
            SELECT job_id, model_id, old_version, new_version, status,
                   samples_count, new_accuracy, created_at, completed_at
            FROM retraining_jobs
            WHERE job_id = $1 AND tenant_id = $2
        """, job_id, tenant_id)
        
        if not row:
            raise HTTPException(404, f"Job {job_id} not found")
    
    return RetrainingJobResponse(
        job_id=str(row["job_id"]),
        model_id=row["model_id"],
        old_version=row["old_version"],
        new_version=row["new_version"],
        status=row["status"],
        samples_count=row["samples_count"],
        new_accuracy=row["new_accuracy"],
        created_at=row["created_at"],
        completed_at=row["completed_at"]
    )