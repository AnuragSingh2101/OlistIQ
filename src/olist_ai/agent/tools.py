"""
Agent Tools for OlistIQ AI Copilot

Each tool is a self-contained function with Pydantic validation,
clear description, and structured JSON-compatible output.
"""
import logging
from typing import List, Optional, Dict, Any
from datetime import datetime
from pydantic import BaseModel, Field

from src.olist_ai.config import PATHS, RISK_THRESHOLDS
from src.olist_ai.ml.features import load_master_data
from src.olist_ai.ml.predict import (
    predict_delivery_risk,
    get_high_risk_orders,
    get_model_info,
)
from src.olist_ai.ml.explain import explain_prediction
from src.olist_ai.rag.retriever import retrieve, RetrievalResult
from src.olist_ai.rag.schemas import DocumentSource

logger = logging.getLogger(__name__)


# ============================================================
# Input/Output Schemas
# ============================================================

class PredictRiskInput(BaseModel):
    order_ids: List[str] = Field(..., min_length=1, max_length=100, description="Order IDs to predict")


class PredictRiskOutput(BaseModel):
    predictions: List[Dict[str, Any]]
    model_info: Dict[str, Any]


class ExplainRiskInput(BaseModel):
    order_id: str = Field(..., description="Order ID to explain")


class ExplainRiskOutput(BaseModel):
    order_id: str
    risk_probability: float
    base_value: float
    prediction: float
    top_contributors: List[Dict[str, Any]]
    method: str


class OrderDetailsInput(BaseModel):
    order_id: str = Field(..., description="Order ID to retrieve")


class OrderDetailsOutput(BaseModel):
    order_id: str
    found: bool
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class DeliveryStatsInput(BaseModel):
    state: Optional[str] = Field(None, description="Filter by customer state (UF)")
    category: Optional[str] = Field(None, description="Filter by primary category")
    date_from: Optional[str] = Field(None, description="Start date (YYYY-MM-DD)")
    date_to: Optional[str] = Field(None, description="End date (YYYY-MM-DD)")


class DeliveryStatsOutput(BaseModel):
    filters: Dict[str, Any]
    total_orders: int
    delivered_orders: int
    late_delivery_rate: float
    avg_delivery_days: float
    avg_estimated_days: float
    by_state: Optional[List[Dict[str, Any]]] = None
    by_category: Optional[List[Dict[str, Any]]] = None


class PolicyRetrievalInput(BaseModel):
    query: str = Field(..., min_length=1, max_length=500, description="Policy question")
    top_k: int = Field(default=3, ge=1, le=5, description="Number of results")
    document: Optional[str] = Field(None, description="Specific document to search")


class PolicyRetrievalOutput(BaseModel):
    query: str
    results: List[Dict[str, Any]]
    total_found: int


class HighRiskOrdersInput(BaseModel):
    threshold: float = Field(default=0.7, ge=0.0, le=1.0, description="Minimum risk probability")
    limit: int = Field(default=10, ge=1, le=100, description="Maximum orders to return")
    state: Optional[str] = Field(None, description="Filter by customer state")
    category: Optional[str] = Field(None, description="Filter by primary category")


class HighRiskOrdersOutput(BaseModel):
    threshold: float
    limit: int
    filters: Dict[str, Any]
    orders: List[Dict[str, Any]]
    count: int


# ============================================================
# Tool Implementations
# ============================================================

def predict_delivery_risk_tool(input_data: PredictRiskInput) -> PredictRiskOutput:
    """
    Predict delivery risk probability for given order IDs.
    
    Uses the trained ML model to predict probability of late delivery.
    Returns risk category based on configured thresholds.
    """
    try:
        predictions = predict_delivery_risk(input_data.order_ids)
        model_info = get_model_info()
        
        return PredictRiskOutput(
            predictions=predictions,
            model_info=model_info
        )
    except Exception as e:
        logger.error(f"predict_delivery_risk_tool error: {e}")
        return PredictRiskOutput(
            predictions=[],
            model_info={"error": str(e)}
        )


def explain_order_risk_tool(input_data: ExplainRiskInput) -> ExplainRiskOutput:
    """
    Generate SHAP explanation for a single order's risk prediction.
    
    Returns feature contributions showing what increases/decreases risk.
    """
    try:
        explanation = explain_prediction(input_data.order_id)
        
        return ExplainRiskOutput(
            order_id=explanation["order_id"],
            risk_probability=explanation["risk_probability"],
            base_value=explanation["base_value"],
            prediction=explanation["prediction"],
            top_contributors=explanation["top_contributors"],
            method=explanation["method"]
        )
    except Exception as e:
        logger.error(f"explain_order_risk_tool error: {e}")
        return ExplainRiskOutput(
            order_id=input_data.order_id,
            risk_probability=0.0,
            base_value=0.0,
            prediction=0.0,
            top_contributors=[],
            method="error"
        )


def get_order_details_tool(input_data: OrderDetailsInput) -> OrderDetailsOutput:
    """
    Retrieve full order details from the master dataset.
    
    Returns all 25 columns for the specified order.
    """
    try:
        df = load_master_data()
        order = df[df["order_id"] == input_data.order_id]
        
        if len(order) == 0:
            return OrderDetailsOutput(
                order_id=input_data.order_id,
                found=False,
                error="Order not found"
            )
        
        # Convert to dict, handling timestamps
        row = order.iloc[0]
        data = {}
        for col in order.columns:
            val = row[col]
            if isinstance(val, (datetime, pd.Timestamp)):
                data[col] = val.isoformat() if pd.notna(val) else None
            elif pd.isna(val):
                data[col] = None
            else:
                data[col] = val
        
        return OrderDetailsOutput(
            order_id=input_data.order_id,
            found=True,
            data=data
        )
    except Exception as e:
        logger.error(f"get_order_details_tool error: {e}")
        return OrderDetailsOutput(
            order_id=input_data.order_id,
            found=False,
            error=str(e)
        )


def get_delivery_statistics_tool(input_data: DeliveryStatsInput) -> DeliveryStatsOutput:
    """
    Get aggregated delivery statistics from the master dataset.
    
    Supports filtering by state, category, and date range.
    """
    try:
        df = load_master_data()
        
        # Apply filters
        filtered = df.copy()
        
        if input_data.state:
            filtered = filtered[filtered["customer_state"] == input_data.state]
        if input_data.category:
            filtered = filtered[filtered["primary_category"] == input_data.category]
        if input_data.date_from:
            filtered = filtered[filtered["order_purchase_timestamp"] >= input_data.date_from]
        if input_data.date_to:
            filtered = filtered[filtered["order_purchase_timestamp"] <= input_data.date_to]
        
        # Overall stats
        total_orders = len(filtered)
        delivered = filtered[filtered["order_status"] == "delivered"]
        delivered_count = len(delivered)
        
        if delivered_count > 0:
            late_rate = delivered["is_delayed"].mean() * 100
            avg_delivery = delivered["delivery_days"].mean()
            avg_estimated = delivered["estimated_days"].mean()
        else:
            late_rate = 0.0
            avg_delivery = 0.0
            avg_estimated = 0.0
        
        # By state (top 10)
        by_state = None
        if delivered_count > 0:
            state_stats = delivered.groupby("customer_state").agg(
                orders=("order_id", "count"),
                late_rate=("is_delayed", "mean"),
                avg_days=("delivery_days", "mean"),
                avg_estimated=("estimated_days", "mean"),
            ).reset_index()
            state_stats["late_rate"] = state_stats["late_rate"] * 100
            by_state = state_stats.nlargest(10, "orders").to_dict("records")
        
        # By category (top 10)
        by_category = None
        if delivered_count > 0:
            cat_stats = delivered.groupby("primary_category").agg(
                orders=("order_id", "count"),
                late_rate=("is_delayed", "mean"),
                avg_days=("delivery_days", "mean"),
            ).reset_index()
            cat_stats["late_rate"] = cat_stats["late_rate"] * 100
            by_category = cat_stats.nlargest(10, "orders").to_dict("records")
        
        return DeliveryStatsOutput(
            filters={
                "state": input_data.state,
                "category": input_data.category,
                "date_from": input_data.date_from,
                "date_to": input_data.date_to,
            },
            total_orders=total_orders,
            delivered_orders=delivered_count,
            late_delivery_rate=round(late_rate, 2),
            avg_delivery_days=round(avg_delivery, 2),
            avg_estimated_days=round(avg_estimated, 2),
            by_state=by_state,
            by_category=by_category,
        )
    except Exception as e:
        logger.error(f"get_delivery_statistics_tool error: {e}")
        return DeliveryStatsOutput(
            filters={},
            total_orders=0,
            delivered_orders=0,
            late_delivery_rate=0.0,
            avg_delivery_days=0.0,
            avg_estimated_days=0.0,
        )


def retrieve_shipping_policy_tool(input_data: PolicyRetrievalInput) -> PolicyRetrievalOutput:
    """
    Retrieve relevant shipping policy passages using RAG.
    
    Searches knowledge base documents for policy information.
    Returns cited sources with similarity scores.
    """
    try:
        # Parse document filter
        doc_filter = None
        if input_data.document:
            try:
                doc_filter = [DocumentSource(input_data.document)]
            except ValueError:
                pass  # Invalid document name, search all
        
        results = retrieve(input_data.query, top_k=input_data.top_k, document_filter=doc_filter)
        
        formatted_results = []
        for r in results:
            formatted_results.append({
                "document": r.chunk.document.value,
                "section": r.chunk.section,
                "text": r.chunk.text[:500],  # Truncate for readability
                "similarity_score": round(r.similarity_score, 4),
                "chunk_id": r.chunk.chunk_id,
            })
        
        return PolicyRetrievalOutput(
            query=input_data.query,
            results=formatted_results,
            total_found=len(formatted_results)
        )
    except Exception as e:
        logger.error(f"retrieve_shipping_policy_tool error: {e}")
        return PolicyRetrievalOutput(
            query=input_data.query,
            results=[],
            total_found=0
        )


def get_high_risk_orders_tool(input_data: HighRiskOrdersInput) -> HighRiskOrdersOutput:
    """
    Get orders with high predicted delivery risk.
    
    Uses ML model to score all eligible orders and returns top risk orders.
    """
    try:
        orders = get_high_risk_orders(
            threshold=input_data.threshold,
            limit=input_data.limit,
            state=input_data.state,
            category=input_data.category
        )
        
        return HighRiskOrdersOutput(
            threshold=input_data.threshold,
            limit=input_data.limit,
            filters={
                "state": input_data.state,
                "category": input_data.category,
            },
            orders=orders,
            count=len(orders)
        )
    except Exception as e:
        logger.error(f"get_high_risk_orders_tool error: {e}")
        return HighRiskOrdersOutput(
            threshold=input_data.threshold,
            limit=input_data.limit,
            filters={},
            orders=[],
            count=0
        )


# ============================================================
# Tool Registry for Agent
# ============================================================

TOOLS = {
    "predict_delivery_risk": {
        "function": predict_delivery_risk_tool,
        "input_schema": PredictRiskInput,
        "output_schema": PredictRiskOutput,
        "description": "Predict delivery risk probability for one or more order IDs. Returns risk probability (0-1) and category (Low/Medium/High/Critical).",
        "parameters": {
            "type": "object",
            "properties": {
                "order_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of order IDs to predict",
                    "minItems": 1,
                    "maxItems": 100
                }
            },
            "required": ["order_ids"]
        }
    },
    "explain_order_risk": {
        "function": explain_order_risk_tool,
        "input_schema": ExplainRiskInput,
        "output_schema": ExplainRiskOutput,
        "description": "Generate SHAP explanation for why an order is predicted to be high/low risk. Shows top contributing features.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Order ID to explain"}
            },
            "required": ["order_id"]
        }
    },
    "get_order_details": {
        "function": get_order_details_tool,
        "input_schema": OrderDetailsInput,
        "output_schema": OrderDetailsOutput,
        "description": "Retrieve complete order details from the database (all 25 columns). Use to get context before predicting or explaining.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Order ID to look up"}
            },
            "required": ["order_id"]
        }
    },
    "get_delivery_statistics": {
        "function": get_delivery_statistics_tool,
        "input_schema": DeliveryStatsInput,
        "output_schema": DeliveryStatsOutput,
        "description": "Get historical delivery statistics: late delivery rate, average transit time, breakdowns by state/category. Use for factual questions about past performance.",
        "parameters": {
            "type": "object",
            "properties": {
                "state": {"type": "string", "description": "Filter by customer state (e.g., 'SP', 'RJ')"},
                "category": {"type": "string", "description": "Filter by product category"},
                "date_from": {"type": "string", "description": "Start date YYYY-MM-DD"},
                "date_to": {"type": "string", "description": "End date YYYY-MM-DD"}
            }
        }
    },
    "retrieve_shipping_policy": {
        "function": retrieve_shipping_policy_tool,
        "input_schema": PolicyRetrievalInput,
        "output_schema": PolicyRetrievalOutput,
        "description": "Search shipping/delivery/refund/seller policies in the knowledge base. Use for policy questions. Returns cited passages with sources.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Policy question or search terms"},
                "top_k": {"type": "integer", "description": "Number of results (1-5)", "default": 3},
                "document": {"type": "string", "description": "Specific document: delivery_policy, shipping_guidelines, refund_policy, seller_performance, logistics_faq"}
            },
            "required": ["query"]
        }
    },
    "get_high_risk_orders": {
        "function": get_high_risk_orders_tool,
        "input_schema": HighRiskOrdersInput,
        "output_schema": HighRiskOrdersOutput,
        "description": "Get list of orders with highest predicted delivery risk. Use for operational prioritization.",
        "parameters": {
            "type": "object",
            "properties": {
                "threshold": {"type": "number", "description": "Minimum risk probability (0-1)", "default": 0.7},
                "limit": {"type": "integer", "description": "Max orders to return", "default": 10},
                "state": {"type": "string", "description": "Filter by customer state"},
                "category": {"type": "string", "description": "Filter by product category"}
            }
        }
    },
}


# Helper to get tool by name
def get_tool(name: str):
    """Get tool definition by name."""
    return TOOLS.get(name)


def list_tools() -> List[Dict[str, Any]]:
    """List all available tools with descriptions."""
    return [
        {
            "name": name,
            "description": tool["description"],
            "parameters": tool["parameters"]
        }
        for name, tool in TOOLS.items()
    ]


if __name__ == "__main__":
    import pandas as pd
    logging.basicConfig(level=logging.INFO)
    
    # Test tools
    print("Testing tools...")
    
    # Test get_delivery_statistics
    stats = get_delivery_statistics_tool(DeliveryStatsInput())
    print(f"\n📊 Delivery Stats: {stats.total_orders} total, {stats.late_delivery_rate}% late")
    
    # Test retrieve_shipping_policy
    policy = retrieve_shipping_policy_tool(PolicyRetrievalInput(query="delayed delivery compensation"))
    print(f"\n📄 Policy Results: {policy.total_found} found")
    for r in policy.results:
        print(f"  - {r['document']} :: {r['section']} (score: {r['similarity_score']})")
    
    print("\n✅ Tools working!")