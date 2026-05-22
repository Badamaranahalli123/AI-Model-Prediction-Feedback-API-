from fastapi import APIRouter, HTTPException, status, Depends, BackgroundTasks
from typing import List, Optional
from datetime import datetime
import hashlib
import json
import uuid

from database import db
from models import (
    PredictionLog, PredictionBatchLog, PredictionResponse, 
    PredictionStatus
)
from auth import verify_model_api_key, get_tenant_from_model_key
import logging

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/predictions", tags=["Predictions"])

def compute_input_hash(input_data: dict) -> str:
    """Compute SHA256 hash of normalized input data"""
    normalized = json.dumps(input_data, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(normalized.encode()).hexdigest()

@router.post("/log", status_code=status.HTTP_201_CREATED)
async def log_prediction(
    log: PredictionLog,
    background_tasks: BackgroundTasks,
    api_key: str = Depends(verify_model_api_key),
    tenant_id: int = Depends(get_tenant_from_model_key)
):
    """
    Log a single model prediction.
    Called by the model server after making a prediction.
    """
    # Auto-compute input hash if only input_data provided
    input_hash = log.input_hash
    if not input_hash and log.input_data:
        input_hash = compute_input_hash(log.input_data)
    
    if not input_hash:
        raise HTTPException(400, "Either input_hash or input_data required")
    
    timestamp = log.timestamp or datetime.utcnow()
    
    # Get user ID if provided (convert from UUID string)
    user_id = None
    if log.user_id:
        async with db.acquire() as conn:
            user_row = await conn.fetchrow(
                "SELECT id FROM users WHERE user_id = $1 AND tenant_id = $2",
                log.user_id, tenant_id
            )
            if user_row:
                user_id = user_row["id"]
    
    async with db.acquire() as conn:
        prediction_id = await conn.fetchval("""
            INSERT INTO predictions 
            (tenant_id, model_id, model_version, input_hash, input_data, 
             output_data, confidence, latency_ms, status, error_message, 
             metadata, user_id, created_at)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13)
            RETURNING prediction_id
        """, tenant_id, log.model_id, log.model_version, input_hash,
           json.dumps(log.input_data) if log.input_data else None,
           json.dumps(log.output_data), log.confidence, log.latency_ms,
           log.status.value, log.error_message,
           json.dumps(log.metadata), user_id, timestamp)
    
    # Check for drift in background (if confidence is low)
    if log.confidence < 0.3:
        background_tasks.add_task(check_low_confidence_alert, log.model_id, log.confidence)
    
    return {"status": "logged", "prediction_id": str(prediction_id)}

@router.post("/batch", status_code=status.HTTP_202_ACCEPTED)
async def log_predictions_batch(
    batch: PredictionBatchLog,
    api_key: str = Depends(verify_model_api_key),
    tenant_id: int = Depends(get_tenant_from_model_key)
):
    """Log multiple predictions in one request"""
    async with db.acquire() as conn:
        async with conn.transaction():
            for log in batch.predictions:
                input_hash = log.input_hash
                if not input_hash and log.input_data:
                    input_hash = compute_input_hash(log.input_data)
                
                timestamp = log.timestamp or datetime.utcnow()
                
                await conn.execute("""
                    INSERT INTO predictions 
                    (tenant_id, model_id, model_version, input_hash, input_data,
                     output_data, confidence, latency_ms, status, error_message,
                     metadata, created_at)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
                """, tenant_id, log.model_id, log.model_version, input_hash,
                   json.dumps(log.input_data) if log.input_data else None,
                   json.dumps(log.output_data), log.confidence, log.latency_ms,
                   log.status.value, log.error_message,
                   json.dumps(log.metadata), timestamp)
    
    return {"status": "logged", "count": len(batch.predictions)}

@router.get("/{prediction_id}", response_model=PredictionResponse)
async def get_prediction(
    prediction_id: str,
    api_key: str = Depends(verify_model_api_key),
    tenant_id: int = Depends(get_tenant_from_model_key)
):
    """Get a specific prediction by ID"""
    async with db.acquire() as conn:
        row = await conn.fetchrow("""
            SELECT prediction_id, model_id, model_version, input_hash,
                   output_data, confidence, latency_ms, status, created_at
            FROM predictions
            WHERE prediction_id = $1 AND tenant_id = $2
        """, prediction_id, tenant_id)
        
        if not row:
            raise HTTPException(404, f"Prediction {prediction_id} not found")
    
    return PredictionResponse(
        prediction_id=str(row["prediction_id"]),
        model_id=row["model_id"],
        model_version=row["model_version"],
        input_hash=row["input_hash"],
        output_data=row["output_data"],
        confidence=row["confidence"],
        latency_ms=row["latency_ms"],
        status=row["status"],
        created_at=row["created_at"]
    )

@router.get("/duplicate/find")
async def find_duplicate_predictions(
    input_hash: str,
    limit: int = 10,
    api_key: str = Depends(verify_model_api_key),
    tenant_id: int = Depends(get_tenant_from_model_key)
):
    """Find predictions with the same input hash (useful for caching)"""
    async with db.acquire() as conn:
        rows = await conn.fetch("""
            SELECT prediction_id, model_id, model_version, output_data, 
                   confidence, created_at
            FROM predictions
            WHERE input_hash = $1 AND tenant_id = $2
            ORDER BY created_at DESC
            LIMIT $3
        """, input_hash, tenant_id, limit)
    
    return {"input_hash": input_hash, "predictions": [dict(row) for row in rows]}

async def check_low_confidence_alert(model_id: str, confidence: float):
    """Background task to alert on consistently low confidence"""
    # This would integrate with your alerting system (Slack, PagerDuty, etc.)
    logger.warning(f"Low confidence prediction for model {model_id}: {confidence}")