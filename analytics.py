from fastapi import APIRouter, HTTPException, Depends
from typing import List, Optional
from datetime import datetime, timedelta
import json
import numpy as np

from database import db
from models import PerformanceQuery, ModelPerformance, DriftDetection
from auth import get_current_user

router = APIRouter(prefix="/analytics", tags=["Analytics"])

@router.post("/performance", response_model=ModelPerformance)
async def get_model_performance(
    query: PerformanceQuery,
    current_user: dict = Depends(get_current_user)
):
    """
    Get detailed performance metrics for a model.
    Includes latency percentiles and accuracy from human feedback.
    """
    tenant_id = current_user["tenant_id"]
    hours = int((query.end_time - query.start_time).total_seconds() / 3600)
    
    async with db.acquire() as conn:
        # Get prediction stats
        pred_stats = await conn.fetchrow("""
            SELECT 
                COUNT(*) as total_predictions,
                AVG(confidence) as avg_confidence,
                PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY latency_ms) as p50_latency,
                PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms) as p95_latency,
                PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY latency_ms) as p99_latency
            FROM predictions
            WHERE model_id = $1 
              AND tenant_id = $2
              AND created_at >= $3 
              AND created_at <= $4
              AND status = 'success'
        """, query.model_id, tenant_id, query.start_time, query.end_time)
        
        # Get accuracy from feedback
        feedback_stats = await conn.fetchrow("""
            SELECT 
                COUNT(f.id) as samples_with_feedback,
                AVG(CASE 
                    WHEN f.feedback_type = 'correct' THEN 1.0
                    WHEN f.feedback_type = 'incorrect' THEN 0.0
                    ELSE NULL 
                END) as accuracy
            FROM predictions p
            JOIN feedback f ON p.id = f.prediction_id
            WHERE p.model_id = $1 
              AND p.tenant_id = $2
              AND f.created_at >= $3 
              AND f.created_at <= $4
        """, query.model_id, tenant_id, query.start_time, query.end_time)
        
        # Get the most common version used
        version_row = await conn.fetchrow("""
            SELECT model_version
            FROM predictions
            WHERE model_id = $1 AND tenant_id = $2
            GROUP BY model_version
            ORDER BY COUNT(*) DESC
            LIMIT 1
        """, query.model_id, tenant_id)
    
    return ModelPerformance(
        model_id=query.model_id,
        model_version=version_row["model_version"] if version_row else "unknown",
        period_hours=hours,
        total_predictions=pred_stats["total_predictions"] or 0,
        avg_confidence=pred_stats["avg_confidence"] or 0.0,
        p50_latency_ms=pred_stats["p50_latency"] or 0.0,
        p95_latency_ms=pred_stats["p95_latency"] or 0.0,
        p99_latency_ms=pred_stats["p99_latency"] or 0.0,
        accuracy_from_feedback=feedback_stats["accuracy"] if feedback_stats else None,
        samples_with_feedback=feedback_stats["samples_with_feedback"] or 0
    )

@router.get("/drift/{model_id}", response_model=DriftDetection)
async def detect_drift(
    model_id: str,
    baseline_days: int = 30,
    recent_days: int = 7,
    current_user: dict = Depends(get_current_user)
):
    """
    Detect data/concept drift by comparing recent predictions against baseline.
    Uses confidence score distribution as a proxy for drift.
    """
    tenant_id = current_user["tenant_id"]
    
    baseline_start = datetime.utcnow() - timedelta(days=baseline_days)
    baseline_end = datetime.utcnow() - timedelta(days=recent_days)
    recent_start = datetime.utcnow() - timedelta(days=recent_days)
    
    async with db.acquire() as conn:
        # Get baseline confidence distribution
        baseline = await conn.fetch("""
            SELECT confidence
            FROM predictions
            WHERE model_id = $1 
              AND tenant_id = $2
              AND created_at >= $3 
              AND created_at <= $4
              AND confidence IS NOT NULL
        """, model_id, tenant_id, baseline_start, baseline_end)
        
        # Get recent confidence distribution
        recent = await conn.fetch("""
            SELECT confidence
            FROM predictions
            WHERE model_id = $1 
              AND tenant_id = $2
              AND created_at >= $3
              AND confidence IS NOT NULL
        """, model_id, tenant_id, recent_start)
    
    if len(baseline) < 100 or len(recent) < 50:
        return DriftDetection(
            model_id=model_id,
            drift_detected=False,
            drift_score=0.0,
            warning_message="Insufficient samples for drift detection",
            recommendations=["Wait for more predictions to accumulate"]
        )
    
    # Calculate drift using Wasserstein distance (Earth Mover's Distance)
    # Simplified: compare mean confidence
    baseline_confidences = [row["confidence"] for row in baseline]
    recent_confidences = [row["confidence"] for row in recent]
    
    baseline_mean = np.mean(baseline_confidences)
    recent_mean = np.mean(recent_confidences)
    drift_score = min(1.0, abs(baseline_mean - recent_mean) / 0.3)  # Normalize
    
    drift_detected = drift_score > 0.2
    
    recommendations = []
    if drift_detected:
        if recent_mean < baseline_mean:
            recommendations.append("Model confidence has decreased - consider retraining")
            recommendations.append("Review input data distribution for changes")
        else:
            recommendations.append("Model behavior has changed - verify if intentional")
        recommendations.append("Collect more feedback to assess accuracy impact")
    
    return DriftDetection(
        model_id=model_id,
        drift_detected=drift_detected,
        drift_score=round(drift_score, 3),
        warning_message=f"Mean confidence dropped from {baseline_mean:.3f} to {recent_mean:.3f}" if drift_detected else None,
        recommendations=recommendations
    )

@router.get("/confusion/{model_id}")
async def get_confusion_matrix(
    model_id: str,
    days: int = 30,
    current_user: dict = Depends(get_current_user)
):
    """
    Get confusion matrix for classification models using human feedback.
    """
    tenant_id = current_user["tenant_id"]
    since = datetime.utcnow() - timedelta(days=days)
    
    async with db.acquire() as conn:
        rows = await conn.fetch("""
            SELECT 
                p.output_data->>'predicted_class' as predicted,
                f.corrected_output->>'true_class' as actual,
                COUNT(*) as count
            FROM predictions p
            JOIN feedback f ON p.id = f.prediction_id
            WHERE p.model_id = $1 
              AND p.tenant_id = $2
              AND f.created_at >= $3
              AND f.feedback_type IN ('correct', 'incorrect')
            GROUP BY predicted, actual
        """, model_id, tenant_id, since)
    
    # Build confusion matrix
    classes = set()
    for row in rows:
        if row["predicted"]:
            classes.add(row["predicted"])
        if row["actual"]:
            classes.add(row["actual"])
    
    classes = sorted(list(classes))
    
    matrix = []
    for actual in classes:
        row_data = []
        for predicted in classes:
            count = next(
                (r["count"] for r in rows if r["predicted"] == predicted and r["actual"] == actual),
                0
            )
            row_data.append(count)
        matrix.append({"actual": actual, "predictions": row_data})
    
    return {
        "model_id": model_id,
        "classes": classes,
        "period_days": days,
        "confusion_matrix": matrix,
        "total_samples": sum(r["count"] for r in rows)
    }