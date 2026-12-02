"""
FastAPI Routes for OlistIQ AI
"""
import logging
from typing import List, Optional
from fastapi import APIRouter, HTTPException, Depends, Query
from fastapi.responses import JSONResponse

from src.olist_ai.api.schemas import (
    HealthResponse, PredictRequest, PredictResponse, PredictResponseItem,
    OrderDetailResponse, HighRiskRequest, HighRiskResponse, HighRiskOrder,
    ExplainRequest, ExplainResponse, ChatRequest, ChatResponse,
    MetricsResponse, DeliveryStatsRequest, DeliveryStatsResponse,
    PolicyRetrievalRequest, PolicyRetrievalResponse, ErrorResponse,
    RiskCategory
)
from src.olist_ai.ml.predict import (
    predict_delivery_risk, get_high_risk_orders, get_model_info,
    clear_cache as clear_predict_cache
)
from src.olist_ai.ml.explain import explain_prediction, clear_cache as clear_explain_cache
from src.olist_ai.ml.features import load_master_data
from src.olist_ai.agent.tools import (
    get_delivery_statistics_tool, retrieve_shipping_policy_tool,
    DeliveryStatsInput, PolicyRetrievalInput
)
from src.olist_ai.agent.orchestrator import run_agent
from src.olist_ai.config import PATHS

logger = logging.getLogger(__name__)

router = APIRouter()

# Session storage for chat (in production, use Redis)
chat_sessions = {}


# Dependency to check model availability
async def check_model_loaded():
    try:
        info = get_model_info()
        if not info.get("best_model"):
            raise HTTPException(status_code=503, detail="Model not trained yet")
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Model unavailable: {e}")


@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint with model status."""
    model_loaded = False
    model_name = None
    
    try:
        info = get_model_info()
        model_loaded = bool(info.get("best_model"))
        model_name = info.get("best_model")
    except Exception:
        pass
    
    return HealthResponse(
        status="healthy" if model_loaded else "degraded",
        model_loaded=model_loaded,
        model_name=model_name
    )


@router.post("/predict", response_model=PredictResponse, tags=["Prediction"], dependencies=[Depends(check_model_loaded)])
async def predict_risk(request: PredictRequest):
    """
    Predict delivery risk for one or more orders.
    
    Returns risk probability and category for each order.
    """
    try:
        predictions = predict_delivery_risk(request.order_ids)
        model_info = get_model_info()
        
        # Convert to response format
        response_items = []
        for p in predictions:
            prob = p["risk_probability"]
            if prob < 0.3:
                cat = RiskCategory.LOW
            elif prob < 0.7:
                cat = RiskCategory.MEDIUM
            elif prob < 0.9:
                cat = RiskCategory.HIGH
            else:
                cat = RiskCategory.CRITICAL
            
            response_items.append(PredictResponseItem(
                order_id=p["order_id"],
                risk_probability=prob,
                risk_category=cat,
                risk_thresholds=p["risk_thresholds"]
            ))
        
        return PredictResponse(
            predictions=response_items,
            model_info=model_info
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed")


@router.get("/orders/high-risk", response_model=HighRiskResponse, tags=["Orders"], dependencies=[Depends(check_model_loaded)])
async def get_high_risk(
    threshold: float = Query(0.7, ge=0.0, le=1.0),
    limit: int = Query(10, ge=1, le=100),
    state: Optional[str] = Query(None),
    category: Optional[str] = Query(None)
):
    """Get orders with highest predicted delivery risk."""
    # FastAPI validates query params automatically via Query()
    try:
        orders = get_high_risk_orders(
            threshold=threshold,
            limit=limit,
            state=state,
            category=category
        )
        
        high_risk_orders = [
            HighRiskOrder(
                order_id=o["order_id"],
                customer_id=o["customer_id"],
                customer_state=o["customer_state"],
                primary_category=o["primary_category"],
                order_purchase_timestamp=str(o["order_purchase_timestamp"]),
                order_estimated_delivery_date=str(o["order_estimated_delivery_date"]),
                total_payment_value=float(o["total_payment_value"]),
                items_count=int(o["items_count"]),
                risk_probability=float(o["risk_probability"]),
                risk_category=o["risk_category"]
            )
            for o in orders
        ]
        
        return HighRiskResponse(
            threshold=threshold,
            limit=limit,
            filters={"state": state, "category": category},
            orders=high_risk_orders,
            count=len(high_risk_orders)
        )
    except Exception as e:
        logger.error(f"High-risk query error: {e}")
        raise HTTPException(status_code=500, detail="Query failed")


@router.get("/orders/{order_id}", response_model=OrderDetailResponse, tags=["Orders"])
async def get_order(order_id: str):
    """Get complete order details by ID."""
    try:
        df = load_master_data()
        order = df[df["order_id"] == order_id]
        
        if len(order) == 0:
            return OrderDetailResponse(
                order_id=order_id,
                found=False,
                error="Order not found"
            )
        
        row = order.iloc[0]
        data = {}
        for col in order.columns:
            val = row[col]
            if hasattr(val, 'isoformat'):
                data[col] = val.isoformat() if not (hasattr(val, 'isna') and val.isna()) else None
            elif hasattr(val, 'item'):  # numpy scalar
                data[col] = val.item()
            else:
                data[col] = val
        
        return OrderDetailResponse(
            order_id=order_id,
            found=True,
            data=data
        )
    except Exception as e:
        logger.error(f"Order lookup error: {e}")
        raise HTTPException(status_code=500, detail="Order lookup failed")


@router.post("/explain/{order_id}", response_model=ExplainResponse, tags=["Explanation"], dependencies=[Depends(check_model_loaded)])
async def explain_order(order_id: str):
    """Get SHAP explanation for an order's risk prediction."""
    try:
        explanation = explain_prediction(order_id)
        
        return ExplainResponse(
            order_id=explanation["order_id"],
            risk_probability=explanation["risk_probability"],
            base_value=explanation["base_value"],
            prediction=explanation["prediction"],
            top_contributors=explanation["top_contributors"],
            method=explanation["method"]
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ImportError:
        raise HTTPException(status_code=503, detail="SHAP not available. Install with: pip install shap")
    except Exception as e:
        logger.error(f"Explanation error: {e}")
        raise HTTPException(status_code=500, detail="Explanation failed")


@router.post("/copilot/chat", response_model=ChatResponse, tags=["Copilot"])
async def chat_with_copilot(request: ChatRequest):
    """
    Chat with the AI Operations Copilot.
    
    The agent can use tools to answer questions about delivery risk,
    order details, statistics, and shipping policies.
    """
    try:
        session_id = request.session_id or "default"
        
        # Run agent
        response = run_agent(request.message)
        
        # Track session
        if session_id not in chat_sessions:
            chat_sessions[session_id] = []
        chat_sessions[session_id].append({
            "user": request.message,
            "assistant": response
        })
        
        # Extract tools used (simple heuristic)
        tools_used = []
        for tool_name in ["predict_delivery_risk", "explain_order_risk", "get_order_details",
                          "get_delivery_statistics", "retrieve_shipping_policy", "get_high_risk_orders"]:
            if tool_name in response:
                tools_used.append(tool_name)
        
        return ChatResponse(
            response=response,
            session_id=session_id,
            tools_used=tools_used
        )
    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail="Chat failed")


@router.get("/metrics", response_model=MetricsResponse, tags=["Metrics"])
async def get_metrics():
    """Get model performance metrics."""
    try:
        info = get_model_info()
        
        return MetricsResponse(
            best_model=info.get("best_model", "unknown"),
            train_cutoff=info.get("train_cutoff", "unknown"),
            n_train=info.get("n_train", 0),
            n_test=info.get("n_test", 0),
            test_metrics=info.get("test_metrics", {}),
            feature_count=info.get("feature_count", 0),
            risk_thresholds=info.get("risk_thresholds", {})
        )
    except Exception as e:
        logger.error(f"Metrics error: {e}")
        raise HTTPException(status_code=500, detail="Metrics unavailable")


@router.post("/statistics/delivery", response_model=DeliveryStatsResponse, tags=["Statistics"])
async def get_delivery_statistics(request: DeliveryStatsRequest):
    """Get historical delivery statistics with optional filters."""
    try:
        input_data = DeliveryStatsInput(
            state=request.state,
            category=request.category,
            date_from=request.date_from,
            date_to=request.date_to
        )
        result = get_delivery_statistics_tool(input_data)
        
        # Convert tool output to API response
        return DeliveryStatsResponse(
            filters=result.filters,
            total_orders=result.total_orders,
            delivered_orders=result.delivered_orders,
            late_delivery_rate=result.late_delivery_rate,
            avg_delivery_days=result.avg_delivery_days,
            avg_estimated_days=result.avg_estimated_days,
            by_state=result.by_state,
            by_category=result.by_category
        )
    except Exception as e:
        logger.error(f"Statistics error: {e}")
        raise HTTPException(status_code=500, detail="Statistics query failed")


@router.post("/policy/retrieve", response_model=PolicyRetrievalResponse, tags=["Policy"])
async def retrieve_policy(request: PolicyRetrievalRequest):
    """Retrieve relevant shipping policy passages."""
    try:
        input_data = PolicyRetrievalInput(
            query=request.query,
            top_k=request.top_k,
            document=request.document
        )
        result = retrieve_shipping_policy_tool(input_data)
        
        # Convert tool output to API response
        return PolicyRetrievalResponse(
            query=result.query,
            results=result.results,
            total_found=result.total_found
        )
    except Exception as e:
        logger.error(f"Policy retrieval error: {e}")
        raise HTTPException(status_code=500, detail="Policy retrieval failed")


# Exception handlers moved to main.py