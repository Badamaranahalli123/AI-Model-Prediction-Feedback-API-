from pydantic import BaseModel, Field, validator
from typing import Optional, Dict, Any, List
from datetime import datetime
from enum import Enum

# === Enums ===

class FeedbackType(str, Enum):
    CORRECT = "correct"
    INCORRECT = "incorrect"
    PARTIAL = "partial"
    NEEDS_REVIEW = "needs_review"

class ModelType(str, Enum):
    CLASSIFICATION = "classification"
    DETECTION = "detection"
    SEGMENTATION = "segmentation"
    NLP = "nlp"

class PredictionStatus(str, Enum):
    SUCCESS = "success"
    FAILED = "failed"
    TIMEOUT = "timeout"

class RetrainingStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

# === Model Registry Models ===

class ModelRegister(BaseModel):
    model_id: str = Field(..., min_length=1, max_length=100)
    model_version: str = Field(..., min_length=1, max_length=20)
    model_name: str = Field(..., min_length=1, max_length=100)
    model_type: ModelType
    description: Optional[str] = None
    input_schema: Optional[Dict[str, Any]] = None
    output_schema: Optional[Dict[str, Any]] = None
    endpoint_url: Optional[str] = None
    is_production: bool = False

class ModelResponse(BaseModel):
    model_id: str
    model_version: str
    model_name: str
    model_type: ModelType
    is_production: bool
    endpoint_url: Optional[str]
    created_at: datetime

# === Prediction Models ===

class PredictionLog(BaseModel):
    model_id: str = Field(..., min_length=1, max_length=100)
    model_version: str = Field(..., min_length=1, max_length=20)
    input_data: Optional[Dict[str, Any]] = None
    input_hash: Optional[str] = Field(None, min_length=32, max_length=64)
    output_data: Dict[str, Any]
    confidence: float = Field(..., ge=0.0, le=1.0)
    latency_ms: float = Field(..., ge=0)
    status: PredictionStatus = PredictionStatus.SUCCESS
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = {}
    user_id: Optional[str] = None
    timestamp: Optional[datetime] = None

    @validator('input_hash', always=True)
    def validate_hash(cls, v, values):
        if not v and not values.get('input_data'):
            raise ValueError('Either input_hash or input_data must be provided')
        return v

class PredictionBatchLog(BaseModel):
    predictions: List[PredictionLog]

class PredictionResponse(BaseModel):
    prediction_id: str
    model_id: str
    model_version: str
    input_hash: Optional[str]
    output_data: Dict[str, Any]
    confidence: float
    latency_ms: float
    status: PredictionStatus
    created_at: datetime

# === Feedback Models ===

class FeedbackSubmit(BaseModel):
    prediction_id: str
    feedback_type: FeedbackType
    corrected_output: Dict[str, Any]
    confidence_score: Optional[float] = Field(None, ge=0.0, le=1.0)
    notes: Optional[str] = None

class FeedbackResponse(BaseModel):
    feedback_id: str
    prediction_id: str
    feedback_type: FeedbackType
    corrected_output: Dict[str, Any]
    reviewed_at: datetime

# === Analytics Models ===

class PerformanceQuery(BaseModel):
    model_id: str
    start_time: datetime
    end_time: datetime
    granularity: str = "hour"  # hour, day, week

class ModelPerformance(BaseModel):
    model_id: str
    model_version: str
    period_hours: int
    total_predictions: int
    avg_confidence: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    accuracy_from_feedback: Optional[float]
    samples_with_feedback: int

class DriftDetection(BaseModel):
    model_id: str
    drift_detected: bool
    drift_score: float  # 0-1, higher = more drift
    warning_message: Optional[str]
    recommendations: List[str]

# === Retraining Models ===

class RetrainingTrigger(BaseModel):
    model_id: str
    current_version: str
    reason: str  # "scheduled", "accuracy_degraded", "manual"
    samples_count: Optional[int] = None

class RetrainingJobResponse(BaseModel):
    job_id: str
    model_id: str
    old_version: str
    new_version: Optional[str]
    status: RetrainingStatus
    samples_count: Optional[int]
    new_accuracy: Optional[float]
    created_at: datetime
    completed_at: Optional[datetime]