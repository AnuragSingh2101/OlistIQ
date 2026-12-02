"""
Prediction Module for Delivery Risk

Provides inference pipeline for single and batch predictions.
Loads trained model and feature schema for validation.
"""
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
import pandas as pd
import numpy as np

from src.olist_ai.config import PATHS, FEATURE_CONFIG, RISK_THRESHOLDS
from src.olist_ai.ml.features import (
    load_master_data,
    prepare_modeling_data,
    build_features,
    validate_features,
    load_feature_schema,
)
from src.olist_ai.ml.train import load_model, load_metrics

logger = logging.getLogger(__name__)


# Global model cache
_cached_model = None
_cached_schema = None
_cached_metrics = None


def get_model() -> Any:
    """Get cached model or load from disk."""
    global _cached_model
    if _cached_model is None:
        _cached_model = load_model()
    return _cached_model


def get_schema() -> dict:
    """Get cached feature schema or load from disk."""
    global _cached_schema
    if _cached_schema is None:
        _cached_schema = load_feature_schema()
    return _cached_schema


def get_metrics() -> dict:
    """Get cached metrics or load from disk."""
    global _cached_metrics
    if _cached_metrics is None:
        _cached_metrics = load_metrics()
    return _cached_metrics


def clear_cache():
    """Clear model cache (useful for testing)."""
    global _cached_model, _cached_schema, _cached_metrics
    _cached_model = None
    _cached_schema = None
    _cached_metrics = None


def prepare_order_features(order_ids: Union[str, List[str]]) -> pd.DataFrame:
    """
    Prepare features for specific order IDs from the master dataset.
    
    Args:
        order_ids: Single order ID string or list of order IDs
        
    Returns:
        DataFrame with feature columns for the specified orders
    """
    if isinstance(order_ids, str):
        order_ids = [order_ids]
    
    df = load_master_data()
    
    # Filter to requested orders
    orders = df[df["order_id"].isin(order_ids)].copy()
    
    if len(orders) == 0:
        raise ValueError(f"No orders found for IDs: {order_ids}")
    
    # Compute num_sellers from order_items (same as training)
    try:
        order_items = pd.read_csv(PATHS.RAW_DIR / "olist_order_items_dataset.csv")
        seller_counts = order_items.groupby("order_id")["seller_id"].nunique().reset_index()
        seller_counts.columns = ["order_id", "num_sellers"]
        orders = orders.merge(seller_counts, on="order_id", how="left")
        orders["num_sellers"] = orders["num_sellers"].fillna(1).astype(int)
    except Exception as e:
        logger.warning(f"Could not compute num_sellers: {e}. Defaulting to 1.")
        orders["num_sellers"] = 1
    
    # Prepare features (same as training but without target)
    # We need to compute the same derived features
    orders["purchase_hour"] = orders["order_purchase_timestamp"].dt.hour
    orders["purchase_weekday"] = orders["order_purchase_timestamp"].dt.weekday
    orders["purchase_month"] = orders["order_purchase_timestamp"].dt.month
    
    orders["estimated_days"] = (
        orders["order_estimated_delivery_date"] - orders["order_purchase_timestamp"]
    ).dt.total_seconds() / (24 * 3600)
    
    orders["freight_to_price_ratio"] = np.where(
        orders["total_items_price"] > 0,
        orders["total_freight_value"] / orders["total_items_price"],
        0
    )
    
    # Ensure categorical columns are strings
    cat_cols = ["primary_category", "customer_state", "payment_type"]
    for col in cat_cols:
        if col in orders.columns:
            orders[col] = orders[col].fillna("Unknown").astype(str)
    
    # Ensure numeric columns are float
    num_cols = FEATURE_CONFIG.NUMERIC_FEATURES
    for col in num_cols:
        if col in orders.columns:
            orders[col] = pd.to_numeric(orders[col], errors="coerce")
    
    # Select only feature columns
    feature_cols = FEATURE_CONFIG.NUMERIC_FEATURES + FEATURE_CONFIG.CATEGORICAL_FEATURES
    missing = [c for c in feature_cols if c not in orders.columns]
    if missing:
        raise ValueError(f"Missing feature columns in order data: {missing}")
    
    X = orders[feature_cols].copy()
    
    # Handle missing values (same as training)
    for col in FEATURE_CONFIG.NUMERIC_FEATURES:
        if col in X.columns and X[col].isna().any():
            median_val = X[col].median()
            X[col] = X[col].fillna(median_val)
    
    for col in FEATURE_CONFIG.CATEGORICAL_FEATURES:
        if col in X.columns and X[col].isna().any():
            mode_val = X[col].mode().iloc[0] if not X[col].mode().empty else "Unknown"
            X[col] = X[col].fillna(mode_val)
    
    return X


def predict_delivery_risk(order_ids: Union[str, List[str]]) -> List[Dict[str, Any]]:
    """
    Predict delivery risk for one or more orders.
    
    Args:
        order_ids: Single order ID or list of order IDs
        
    Returns:
        List of prediction dictionaries with:
        - order_id
        - risk_probability (0-1)
        - risk_category (Low/Medium/High/Critical)
        - key_factors (top 3 feature contributions if SHAP available)
    """
    if isinstance(order_ids, str):
        order_ids = [order_ids]
    
    # Load model and schema
    model = get_model()
    schema = get_schema()
    
    # Prepare features
    X = prepare_order_features(order_ids)
    
    # Validate against schema
    validate_features(X, schema)
    
    # Predict probabilities
    probabilities = model.predict_proba(X)[:, 1]
    
    # Build results
    results = []
    for i, order_id in enumerate(order_ids):
        prob = float(probabilities[i])
        
        # Determine risk category
        if prob < RISK_THRESHOLDS.LOW_MAX:
            category = "Low"
        elif prob < RISK_THRESHOLDS.MEDIUM_MAX:
            category = "Medium"
        elif prob < RISK_THRESHOLDS.HIGH_MAX:
            category = "High"
        else:
            category = "Critical"
        
        results.append({
            "order_id": order_id,
            "risk_probability": round(prob, 4),
            "risk_category": category,
            "risk_thresholds": {
                "low_max": RISK_THRESHOLDS.LOW_MAX,
                "medium_max": RISK_THRESHOLDS.MEDIUM_MAX,
                "high_max": RISK_THRESHOLDS.HIGH_MAX,
            }
        })
    
    return results


def predict_batch(df: pd.DataFrame) -> pd.DataFrame:
    """
    Predict delivery risk for all orders in a DataFrame.
    
    Args:
        df: DataFrame with order_id column and feature columns
        
    Returns:
        DataFrame with added risk_probability and risk_category columns
    """
    model = get_model()
    schema = get_schema()
    
    # Validate features
    feature_cols = FEATURE_CONFIG.NUMERIC_FEATURES + FEATURE_CONFIG.CATEGORICAL_FEATURES
    X = df[feature_cols].copy()
    validate_features(X, schema)
    
    # Predict
    probabilities = model.predict_proba(X)[:, 1]
    
    # Add predictions
    result = df.copy()
    result["risk_probability"] = probabilities
    result["risk_category"] = pd.cut(
        probabilities,
        bins=[0, RISK_THRESHOLDS.LOW_MAX, RISK_THRESHOLDS.MEDIUM_MAX, RISK_THRESHOLDS.HIGH_MAX, 1.0],
        labels=["Low", "Medium", "High", "Critical"],
        include_lowest=True
    )
    
    return result


def get_high_risk_orders(
    threshold: float = 0.7,
    limit: int = 100,
    state: Optional[str] = None,
    category: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Get high-risk orders from the master dataset.
    
    Args:
        threshold: Minimum risk probability (default: 0.7 = High)
        limit: Maximum number of orders to return
        state: Filter by customer state (optional)
        category: Filter by primary category (optional)
        
    Returns:
        List of high-risk order dictionaries
    """
    df = load_master_data()
    
    # Filter to delivered orders with valid timestamps for prediction
    delivered = df[
        (df["order_status"] == "delivered") &
        (df["order_purchase_timestamp"].notna()) &
        (df["order_estimated_delivery_date"].notna())
    ].copy()
    
    # Apply filters
    if state:
        delivered = delivered[delivered["customer_state"] == state]
    if category:
        delivered = delivered[delivered["primary_category"] == category]
    
    if len(delivered) == 0:
        return []
    
    # Prepare features (same as training)
    from src.olist_ai.ml.features import prepare_modeling_data
    prepared = prepare_modeling_data(delivered)
    
    # Predict for all
    predictions = predict_batch(prepared)
    
    # Filter high risk
    high_risk = predictions[predictions["risk_probability"] >= threshold]
    high_risk = high_risk.nlargest(limit, "risk_probability")
    
    # Select relevant columns for output
    output_cols = [
        "order_id", "customer_id", "customer_state", "primary_category",
        "order_purchase_timestamp", "order_estimated_delivery_date",
        "total_payment_value", "items_count", "risk_probability", "risk_category"
    ]
    available_cols = [c for c in output_cols if c in high_risk.columns]
    
    return high_risk[available_cols].to_dict("records")


def get_model_info() -> Dict[str, Any]:
    """Get information about the loaded model."""
    metrics = get_metrics()
    return {
        "best_model": metrics.get("best_model"),
        "train_cutoff": metrics.get("train_cutoff"),
        "n_train": metrics.get("n_train"),
        "n_test": metrics.get("n_test"),
        "test_metrics": metrics.get("all_metrics", {}).get(metrics.get("best_model", ""), {}),
        "feature_count": len(get_schema()["features"]),
        "risk_thresholds": {
            "low_max": RISK_THRESHOLDS.LOW_MAX,
            "medium_max": RISK_THRESHOLDS.MEDIUM_MAX,
            "high_max": RISK_THRESHOLDS.HIGH_MAX,
        }
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test prediction
    try:
        # Get a sample order ID from master data
        df = load_master_data()
        sample_ids = df["order_id"].head(5).tolist()
        
        print(f"Testing prediction on {len(sample_ids)} orders...")
        results = predict_delivery_risk(sample_ids)
        
        for r in results:
            print(f"  {r['order_id']}: {r['risk_probability']:.4f} ({r['risk_category']})")
        
        print("\nModel info:")
        info = get_model_info()
        print(f"  Best model: {info['best_model']}")
        print(f"  Test ROC-AUC: {info['test_metrics'].get('roc_auc', 'N/A')}")
        
    except FileNotFoundError as e:
        print(f"❌ {e}")
        print("Run training first: python -m src.olist_ai.ml.train")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()