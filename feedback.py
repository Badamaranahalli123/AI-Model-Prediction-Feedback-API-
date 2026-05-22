from fastapi import APIRouter, HTTPException, status, Depends
from typing import List, Optional
from datetime import datetime
import json

from database import db
from models import FeedbackSubmit, FeedbackResponse, FeedbackType
from auth import get_current_user
import logging

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/feedback", tags=["Feedback"])

@router.post("", status_code=status.HTTP_201_CREATED, response_model=FeedbackResponse)
async def submit_feedback(
    feedback: FeedbackSubmit,
    current_user: dict = Depends(get_current_user)
):
    """
    Submit human feedback for a prediction.
    This is the core of the human-in-the-loop system.
    """
    tenant_id = current_user["tenant_id"]
    user_id = current_user["user_id"]
    
    async with db.acquire() as conn:
        # Verify prediction exists and belongs to this tenant
        prediction = await conn.fetchrow("""
            SELECT p.id, p.output_data, p.model_id, p.model_version
            FROM predictions p
            WHERE p.prediction_id = $1 AND p.tenant_id = $2
        """, feedback.prediction_id, tenant_id)
        
        if not prediction:
            raise HTTPException(404, f"Prediction {feedback.prediction_id} not found")
        
        # Check if feedback already exists for this prediction
        existing = await conn.fetchval("""
            SELECT 1 FROM feedback WHERE prediction_id = $1
        """, prediction["id"])
        
        if existing:
            raise HTTPException(409, "Feedback already submitted for this prediction")
        
        # Insert feedback
        feedback_id = await conn.fetchval("""
            INSERT INTO feedback 
            (tenant_id, prediction_id, user_id, feedback_type, 
             original_output, corrected_output, confidence_score, notes)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
            RETURNING feedback_id
        """, tenant_id, prediction["id"], user_id, feedback.feedback_type.value,
           json.dumps(prediction["output_data"]),
           json.dumps(feedback.corrected_output),
           feedback.confidence_score, feedback.notes)
    
    logger.info(f"Feedback {feedback_id} submitted for prediction {feedback.prediction_id}")
    
    return FeedbackResponse(
        feedback_id=str(feedback_id),
        prediction_id=feedback.prediction_id,
        feedback_type=feedback.feedback_type,
        corrected_output=feedback.corrected_output,
        reviewed_at=datetime.utcnow()
    )

@router.get("/pending", response_model=List[dict])
async def get_pending_feedback(
    limit: int = 100,
    current_user: dict = Depends(get_current_user)
):
    """
    Get feedback that hasn't been processed for retraining.
    Called by the retraining pipeline to fetch new data.
    """
    tenant_id = current_user["tenant_id"]
    
    async with db.acquire() as conn:
        rows = await conn.fetch("""
            SELECT f.feedback_id, f.prediction_id, p.input_hash, 
                   p.input_data, p.output_data as predicted_output,
                   f.corrected_output, f.feedback_type, f.confidence_score,
                   p.model_id, p.model_version, f.created_at
            FROM feedback f
            JOIN predictions p ON f.prediction_id = p.id
            WHERE f.processed_for_retraining = FALSE 
              AND f.tenant_id = $1
            ORDER BY f.created_at ASC
            LIMIT $2
        """, tenant_id, limit)
    
    result = []
    for row in rows:
        item = dict(row)
        item["feedback_id"] = str(item["feedback_id"])
        item["prediction_id"] = str(item["prediction_id"])
        result.append(item)
    
    return result

@router.post("/{feedback_id}/mark_processed")
async def mark_feedback_processed(
    feedback_id: str,
    current_user: dict = Depends(get_current_user)
):
    """Mark feedback as consumed by retraining pipeline"""
    tenant_id = current_user["tenant_id"]
    
    async with db.acquire() as conn:
        result = await conn.execute("""
            UPDATE feedback 
            SET processed_for_retraining = TRUE, processed_at = NOW()
            WHERE feedback_id = $1 AND tenant_id = $2 
              AND processed_for_retraining = FALSE
        """, feedback_id, tenant_id)
        
        if result == "UPDATE 0":
            raise HTTPException(404, f"Feedback {feedback_id} not found or already processed")
    
    return {"status": "marked_processed", "feedback_id": feedback_id}

@router.get("/stats")
async def get_feedback_stats(
    model_id: Optional[str] = None,
    days: int = 30,
    current_user: dict = Depends(get_current_user)
):
    """Get statistics about feedback collection"""
    tenant_id = current_user["tenant_id"]
    
    since = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
    # Subtract days using PostgreSQL interval
    
    query = """
        SELECT 
            feedback_type,
            COUNT(*) as count,
            DATE(created_at) as date
        FROM feedback f
        JOIN predictions p ON f.prediction_id = p.id
        WHERE f.tenant_id = $1
          AND f.created_at >= NOW() - INTERVAL '%s days'
    """ % days
    
    params = [tenant_id]
    param_idx = 2
    
    if model_id:
        query += f" AND p.model_id = ${param_idx}"
        params.append(model_id)
        param_idx += 1
    
    query += " GROUP BY feedback_type, DATE(created_at) ORDER BY date DESC"
    
    async with db.acquire() as conn:
        rows = await conn.fetch(query, *params)
    
    # Aggregate stats
    stats = {}
    for row in rows:
        stats[row["feedback_type"]] = stats.get(row["feedback_type"], 0) + row["count"]
    
    return {
        "period_days": days,
        "total_feedback": sum(stats.values()),
        "by_type": stats,
        "detailed": [dict(row) for row in rows]
    }