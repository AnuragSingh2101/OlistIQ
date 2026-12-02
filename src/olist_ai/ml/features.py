"""
Feature Engineering for Delivery Risk Prediction

This module builds order-level features from the Olist master dataset.
CRITICAL: Only uses features available at prediction time (order purchase/approval).
Prevents data leakage by excluding post-delivery information.
"""
from pathlib import Path
import pandas as pd
import numpy as np
from typing import Tuple, List, Optional
import logging

from src.olist_ai.config import PATHS, FEATURE_CONFIG, MODEL_CONFIG

logger = logging.getLogger(__name__)

# Leakage prevention: columns that MUST NOT be used as features
LEAKAGE_COLUMNS = {
    "delivery_days",
    "is_delayed",
    "order_delivered_customer_date",
    "order_delivered_carrier_date",
    "review_score",
    "order_status",
    "order_approved_at",  # Conservative: may not be available at prediction time
}

# Target column
TARGET_COLUMN = MODEL_CONFIG.TARGET_COLUMN


def load_master_data() -> pd.DataFrame:
    """
    Load the clean master dataset.
    
    Returns:
        DataFrame with 99,441 orders and 25 columns
    """
    if not PATHS.MASTER_CSV.exists():
        raise FileNotFoundError(
            f"Master dataset not found at {PATHS.MASTER_CSV}. "
            f"Run `python src/clean_data.py` first."
        )
    
    df = pd.read_csv(PATHS.MASTER_CSV)
    
    # Parse timestamps
    timestamp_cols = [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]
    for col in timestamp_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    
    logger.info(f"Loaded master data: {len(df)} orders, {len(df.columns)} columns")
    return df


def prepare_modeling_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare data for modeling: filter to delivered orders with valid dates,
    compute target, and create time-based features.
    
    Args:
        df: Raw master DataFrame
        
    Returns:
        DataFrame ready for feature engineering
    """
    # Filter to delivered orders with valid purchase and delivery timestamps
    delivered = df[
        (df["order_status"] == "delivered") &
        (df["order_purchase_timestamp"].notna()) &
        (df["order_delivered_customer_date"].notna()) &
        (df["order_estimated_delivery_date"].notna())
    ].copy()
    
    logger.info(f"Delivered orders with valid timestamps: {len(delivered)}")
    
    # Compute num_sellers from order_items (available at purchase time)
    # Load order_items to get seller count per order
    try:
        from src.olist_ai.config import PATHS
        order_items = pd.read_csv(PATHS.RAW_DIR / "olist_order_items_dataset.csv")
        seller_counts = order_items.groupby("order_id")["seller_id"].nunique().reset_index()
        seller_counts.columns = ["order_id", "num_sellers"]
        delivered = delivered.merge(seller_counts, on="order_id", how="left")
        delivered["num_sellers"] = delivered["num_sellers"].fillna(1).astype(int)
    except Exception as e:
        logger.warning(f"Could not compute num_sellers: {e}. Defaulting to 1.")
        delivered["num_sellers"] = 1
    
    # Target: late delivery (1) vs on-time (0)
    delivered[TARGET_COLUMN] = (
        delivered["order_delivered_customer_date"] > delivered["order_estimated_delivery_date"]
    ).astype(int)
    
    # Time-based features (available at purchase time)
    delivered["purchase_hour"] = delivered["order_purchase_timestamp"].dt.hour
    delivered["purchase_weekday"] = delivered["order_purchase_timestamp"].dt.weekday  # 0=Mon
    delivered["purchase_month"] = delivered["order_purchase_timestamp"].dt.month
    
    # Estimated delivery duration (promised SLA in days)
    delivered["estimated_days"] = (
        delivered["order_estimated_delivery_date"] - delivered["order_purchase_timestamp"]
    ).dt.total_seconds() / (24 * 3600)
    
    # Freight to price ratio (logistics cost burden)
    delivered["freight_to_price_ratio"] = np.where(
        delivered["total_items_price"] > 0,
        delivered["total_freight_value"] / delivered["total_items_price"],
        0
    )
    
    # Ensure categorical columns are strings
    cat_cols = ["primary_category", "customer_state", "payment_type"]
    for col in cat_cols:
        if col in delivered.columns:
            delivered[col] = delivered[col].fillna("Unknown").astype(str)
    
    # Ensure numeric columns are float
    num_cols = [
        "items_count", "num_sellers", "total_items_price", "total_freight_value",
        "total_payment_value", "payment_installments_max", "estimated_days",
        "freight_to_price_ratio", "purchase_hour", "purchase_weekday", "purchase_month"
    ]
    for col in num_cols:
        if col in delivered.columns:
            delivered[col] = pd.to_numeric(delivered[col], errors="coerce")
    
    return delivered


def build_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Build feature matrix X and target vector y from prepared data.
    
    Args:
        df: Prepared DataFrame from prepare_modeling_data()
        
    Returns:
        Tuple of (X, y) where X contains only allowed features
    """
    # Select feature columns
    feature_cols = FEATURE_CONFIG.NUMERIC_FEATURES + FEATURE_CONFIG.CATEGORICAL_FEATURES
    
    # Verify all feature columns exist
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    
    # Check for leakage columns accidentally included
    leakage_found = [c for c in feature_cols if c in LEAKAGE_COLUMNS]
    if leakage_found:
        raise ValueError(f"LEAKAGE DETECTED: These columns must not be used as features: {leakage_found}")
    
    X = df[feature_cols].copy()
    y = df[TARGET_COLUMN].copy()
    
    # Handle missing values in features
    # Numeric: fill with median
    for col in FEATURE_CONFIG.NUMERIC_FEATURES:
        if col in X.columns and X[col].isna().any():
            median_val = X[col].median()
            X[col] = X[col].fillna(median_val)
            logger.warning(f"Filled {X[col].isna().sum()} missing values in {col} with median: {median_val}")
    
    # Categorical: fill with mode
    for col in FEATURE_CONFIG.CATEGORICAL_FEATURES:
        if col in X.columns and X[col].isna().any():
            mode_val = X[col].mode().iloc[0] if not X[col].mode().empty else "Unknown"
            X[col] = X[col].fillna(mode_val)
            logger.warning(f"Filled missing values in {col} with mode: {mode_val}")
    
    logger.info(f"Built feature matrix: {X.shape[0]} samples, {X.shape[1]} features")
    logger.info(f"Target distribution: {y.value_counts().to_dict()}")
    
    return X, y


def chronological_split(
    df: pd.DataFrame,
    cutoff_date: str = MODEL_CONFIG.TRAIN_CUTOFF_DATE
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data chronologically by purchase timestamp.
    
    Args:
        df: Prepared DataFrame with order_purchase_timestamp
        cutoff_date: ISO date string for train/test split
        
    Returns:
        Tuple of (train_df, test_df)
    """
    cutoff = pd.Timestamp(cutoff_date)
    
    train_df = df[df["order_purchase_timestamp"] < cutoff].copy()
    test_df = df[df["order_purchase_timestamp"] >= cutoff].copy()
    
    logger.info(f"Chronological split at {cutoff_date}:")
    logger.info(f"  Train: {len(train_df)} orders ({train_df['order_purchase_timestamp'].min()} to {train_df['order_purchase_timestamp'].max()})")
    logger.info(f"  Test:  {len(test_df)} orders ({test_df['order_purchase_timestamp'].min()} to {test_df['order_purchase_timestamp'].max()})")
    
    if len(train_df) == 0 or len(test_df) == 0:
        raise ValueError("Split resulted in empty train or test set. Check cutoff date.")
    
    return train_df, test_df


def get_feature_schema(X: pd.DataFrame) -> dict:
    """
    Generate feature schema for validation and serialization.
    
    Args:
        X: Feature matrix
        
    Returns:
        Dictionary with feature names, types, and categories
    """
    schema = {
        "features": [],
        "target": TARGET_COLUMN,
        "numeric_features": FEATURE_CONFIG.NUMERIC_FEATURES,
        "categorical_features": FEATURE_CONFIG.CATEGORICAL_FEATURES,
    }
    
    for col in X.columns:
        if col in FEATURE_CONFIG.NUMERIC_FEATURES:
            schema["features"].append({
                "name": col,
                "type": "numeric",
                "dtype": str(X[col].dtype),
            })
        elif col in FEATURE_CONFIG.CATEGORICAL_FEATURES:
            categories = sorted(X[col].dropna().unique().tolist())
            schema["features"].append({
                "name": col,
                "type": "categorical",
                "categories": categories,
                "dtype": str(X[col].dtype),
            })
    
    return schema


def validate_features(X: pd.DataFrame, schema: dict) -> bool:
    """
    Validate feature matrix against saved schema.
    
    Args:
        X: Feature matrix to validate
        schema: Schema from get_feature_schema()
        
    Returns:
        True if valid, raises ValueError otherwise
    """
    expected_features = [f["name"] for f in schema["features"]]
    actual_features = list(X.columns)
    
    if set(expected_features) != set(actual_features):
        missing = set(expected_features) - set(actual_features)
        extra = set(actual_features) - set(expected_features)
        raise ValueError(f"Feature mismatch. Missing: {missing}, Extra: {extra}")
    
    # Check categorical values
    for feat in schema["features"]:
        if feat["type"] == "categorical":
            col = feat["name"]
            allowed = set(feat["categories"])
            actual = set(X[col].dropna().unique())
            unexpected = actual - allowed
            if unexpected:
                logger.warning(f"Column {col} has unexpected categories: {unexpected}")
    
    return True


# Convenience function for end-to-end feature preparation
def prepare_train_test_data() -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, dict]:
    """
    Complete pipeline: load data -> prepare -> split -> build features.
    
    Returns:
        X_train, y_train, X_test, y_test, feature_schema
    """
    df = load_master_data()
    prepared = prepare_modeling_data(df)
    train_df, test_df = chronological_split(prepared)
    
    X_train, y_train = build_features(train_df)
    X_test, y_test = build_features(test_df)
    
    schema = get_feature_schema(X_train)
    
    return X_train, y_train, X_test, y_test, schema


def load_feature_schema(schema_path: Path = None) -> dict:
    """
    Load saved feature schema from disk.
    
    Args:
        schema_path: Path to schema file (default: configured path)
        
    Returns:
        Feature schema dictionary
    """
    if schema_path is None:
        schema_path = PATHS.FEATURE_SCHEMA_PATH
    
    if not schema_path.exists():
        raise FileNotFoundError(f"Feature schema not found at {schema_path}. Run training first.")
    
    import json
    with open(schema_path, "r") as f:
        return json.load(f)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test feature preparation
    try:
        X_train, y_train, X_test, y_test, schema = prepare_train_test_data()
        print(f"\n✅ Feature preparation successful!")
        print(f"Train: {X_train.shape}, Test: {X_test.shape}")
        print(f"Features: {len(schema['features'])}")
        print(f"Target distribution (train): {y_train.value_counts().to_dict()}")
        print(f"Target distribution (test): {y_test.value_counts().to_dict()}")
    except FileNotFoundError as e:
        print(f"❌ {e}")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()