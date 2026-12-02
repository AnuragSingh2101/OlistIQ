"""
Pydantic Schemas for FastAPI
"""
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime
from enum import Enum


class RiskCategory(str, Enum):
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"
    CRITICAL = "Critical"


class HealthResponse(BaseModel):
    status: str = "healthy"
    service: str = "OlistIQ AI API"
    version: str = "0.1.0"
    model_loaded: bool
    model_name: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class PredictRequest(BaseModel):
    order_ids: List[str] = Field(..., min_length=1, max_length=100)


class PredictResponseItem(BaseModel):
    order_id: str
    risk_probability: float = Field(..., ge=0.0, le=1.0)
    risk_category: RiskCategory
    risk_thresholds: Dict[str, float]


class PredictResponse(BaseModel):
    predictions: List[PredictResponseItem]
    model_info: Dict[str, Any]


class OrderDetailResponse(BaseModel):
    order_id: str
    found: bool
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class HighRiskRequest(BaseModel):
    threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    limit: int = Field(default=10, ge=1, le=100)
    state: Optional[str] = None
    category: Optional[str] = None


class HighRiskOrder(BaseModel):
    order_id: str
    customer_id: str
    customer_state: str
    primary_category: str
    order_purchase_timestamp: str
    order_estimated_delivery_date: str
    total_payment_value: float
    items_count: int
    risk_probability: float
    risk_category: str


class HighRiskResponse(BaseModel):
    threshold: float
    limit: int
    filters: Dict[str, Any]
    orders: List[HighRiskOrder]
    count: int


class ExplainRequest(BaseModel):
    order_id: str


class ExplainResponse(BaseModel):
    order_id: str
    risk_probability: float
    base_value: float
    prediction: float
    top_contributors: List[Dict[str, Any]]
    method: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    session_id: Optional[str] = None


class ChatResponse(BaseModel):
    response: str
    session_id: str
    tools_used: List[str] = []
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class MetricsResponse(BaseModel):
    best_model: str
    train_cutoff: str
    n_train: int
    n_test: int
    test_metrics: Dict[str, Any]
    feature_count: int
    risk_thresholds: Dict[str, float]


class DeliveryStatsRequest(BaseModel):
    state: Optional[str] = None
    category: Optional[str] = None
    date_from: Optional[str] = None
    date_to: Optional[str] = None


class DeliveryStatsResponse(BaseModel):
    filters: Dict[str, Any]
    total_orders: int
    delivered_orders: int
    late_delivery_rate: float
    avg_delivery_days: float
    avg_estimated_days: float
    by_state: Optional[List[Dict[str, Any]]] = None
    by_category: Optional[List[Dict[str, Any]]] = None


class PolicyRetrievalRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(default=3, ge=1, le=5)
    document: Optional[str] = None


class PolicyRetrievalResponse(BaseModel):
    query: str
    results: List[Dict[str, Any]]
    total_found: int


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)