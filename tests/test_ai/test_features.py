"""
Tests for Feature Engineering Module
"""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path

from src.olist_ai.ml.features import (
    load_master_data,
    prepare_modeling_data,
    build_features,
    chronological_split,
    get_feature_schema,
    validate_features,
    LEAKAGE_COLUMNS,
    TARGET_COLUMN,
    prepare_train_test_data,
)
from src.olist_ai.config import FEATURE_CONFIG, MODEL_CONFIG


class TestFeatureEngineering:
    """Test feature engineering pipeline."""
    
    @pytest.fixture(scope="class")
    def master_df(self):
        """Load master data."""
        try:
            return load_master_data()
        except FileNotFoundError:
            pytest.skip("Master dataset not found. Run src/clean_data.py first.")
    
    @pytest.fixture(scope="class")
    def prepared_df(self, master_df):
        """Prepare modeling data."""
        return prepare_modeling_data(master_df)
    
    def test_load_master_data(self, master_df):
        """Test master data loads correctly."""
        assert len(master_df) > 0
        assert "order_id" in master_df.columns
        assert master_df["order_id"].nunique() == len(master_df)
    
    def test_prepare_modeling_data_filters_delivered(self, prepared_df, master_df):
        """Test only delivered orders with valid timestamps are kept."""
        # All orders should be delivered
        assert (prepared_df["order_status"] == "delivered").all()
        # No null purchase timestamps
        assert prepared_df["order_purchase_timestamp"].notna().all()
        # No null delivery timestamps
        assert prepared_df["order_delivered_customer_date"].notna().all()
        # No null estimated delivery timestamps
        assert prepared_df["order_estimated_delivery_date"].notna().all()
        # Target column exists
        assert TARGET_COLUMN in prepared_df.columns
        # Target is binary
        assert set(prepared_df[TARGET_COLUMN].unique()).issubset({0, 1})
    
    def test_time_features_created(self, prepared_df):
        """Test time-based features are created."""
        assert "purchase_hour" in prepared_df.columns
        assert "purchase_weekday" in prepared_df.columns
        assert "purchase_month" in prepared_df.columns
        assert "estimated_days" in prepared_df.columns
        
        # Valid ranges
        assert prepared_df["purchase_hour"].between(0, 23).all()
        assert prepared_df["purchase_weekday"].between(0, 6).all()
        assert prepared_df["purchase_month"].between(1, 12).all()
        assert prepared_df["estimated_days"].min() >= 0
    
    def test_freight_ratio_created(self, prepared_df):
        """Test freight to price ratio feature."""
        assert "freight_to_price_ratio" in prepared_df.columns
        assert prepared_df["freight_to_price_ratio"].min() >= 0
    
    def test_build_features_selects_correct_columns(self, prepared_df):
        """Test feature matrix has correct columns."""
        X, y = build_features(prepared_df)
        
        expected_features = FEATURE_CONFIG.NUMERIC_FEATURES + FEATURE_CONFIG.CATEGORICAL_FEATURES
        assert list(X.columns) == expected_features
        assert len(y) == len(X)
        assert y.name == TARGET_COLUMN
    
    def test_no_leakage_columns_in_features(self, prepared_df):
        """Test that leakage columns are NOT in features."""
        X, _ = build_features(prepared_df)
        
        for col in LEAKAGE_COLUMNS:
            assert col not in X.columns, f"LEAKAGE: {col} found in features!"
    
    def test_target_not_in_features(self, prepared_df):
        """Test target column is not in features."""
        X, _ = build_features(prepared_df)
        assert TARGET_COLUMN not in X.columns
    
    def test_missing_values_handled(self, prepared_df):
        """Test missing values are filled."""
        X, _ = build_features(prepared_df)
        assert X.isna().sum().sum() == 0, "Features should have no missing values"
    
    def test_chronological_split(self, prepared_df):
        """Test chronological train/test split."""
        train_df, test_df = chronological_split(prepared_df)
        
        assert len(train_df) > 0
        assert len(test_df) > 0
        assert len(train_df) + len(test_df) == len(prepared_df)
        
        # Train dates should be before test dates
        train_max = train_df["order_purchase_timestamp"].max()
        test_min = test_df["order_purchase_timestamp"].min()
        assert train_max < test_min, "Chronological split violated!"
        
        # Cutoff should be respected
        cutoff = pd.Timestamp(MODEL_CONFIG.TRAIN_CUTOFF_DATE)
        assert train_max < cutoff
        assert test_min >= cutoff
    
    def test_feature_schema_generation(self, prepared_df):
        """Test feature schema is generated correctly."""
        X, _ = build_features(prepared_df)
        schema = get_feature_schema(X)
        
        assert "features" in schema
        assert "target" in schema
        assert "numeric_features" in schema
        assert "categorical_features" in schema
        assert schema["target"] == TARGET_COLUMN
        assert len(schema["features"]) == len(X.columns)
        
        # Check each feature has required fields
        for feat in schema["features"]:
            assert "name" in feat
            assert "type" in feat
            assert "dtype" in feat
            if feat["type"] == "categorical":
                assert "categories" in feat
                assert len(feat["categories"]) > 0
    
    def test_feature_validation(self, prepared_df):
        """Test feature validation against schema."""
        X, _ = build_features(prepared_df)
        schema = get_feature_schema(X)
        
        # Should pass with same features
        assert validate_features(X, schema) is True
        
        # Should fail with missing column
        X_missing = X.drop(columns=[X.columns[0]])
        with pytest.raises(ValueError, match="Missing"):
            validate_features(X_missing, schema)
        
        # Should fail with extra column
        X_extra = X.copy()
        X_extra["extra_column"] = 1
        with pytest.raises(ValueError, match="Extra"):
            validate_features(X_extra, schema)
    
    def test_prepare_train_test_data(self, prepared_df):
        """Test end-to-end train/test preparation."""
        X_train, y_train, X_test, y_test, schema = prepare_train_test_data()
        
        assert len(X_train) > 0
        assert len(X_test) > 0
        assert len(X_train) + len(X_test) > 0
        assert list(X_train.columns) == list(X_test.columns)
        assert y_train.name == TARGET_COLUMN
        assert y_test.name == TARGET_COLUMN
        
        # Both should have both classes
        assert set(y_train.unique()).issuperset({0, 1})
        assert set(y_test.unique()).issuperset({0, 1})
    
    def test_categorical_features_are_strings(self, prepared_df):
        """Test categorical features are string type."""
        X, _ = build_features(prepared_df)
        
        for col in FEATURE_CONFIG.CATEGORICAL_FEATURES:
            assert X[col].dtype == "object" or pd.api.types.is_string_dtype(X[col])
    
    def test_numeric_features_are_numeric(self, prepared_df):
        """Test numeric features are numeric type."""
        X, _ = build_features(prepared_df)
        
        for col in FEATURE_CONFIG.NUMERIC_FEATURES:
            assert pd.api.types.is_numeric_dtype(X[col])


class TestLeakagePrevention:
    """Explicit tests for data leakage prevention."""
    
    @pytest.fixture(scope="class")
    def master_df(self):
        try:
            return load_master_data()
        except FileNotFoundError:
            pytest.skip("Master dataset not found.")
    
    def test_delivery_days_not_in_features(self, master_df):
        """Ensure delivery_days is never used as feature."""
        prepared = prepare_modeling_data(master_df)
        X, _ = build_features(prepared)
        assert "delivery_days" not in X.columns
    
    def test_is_delayed_not_in_features(self, master_df):
        """Ensure is_delayed (target) is not in features."""
        prepared = prepare_modeling_data(master_df)
        X, _ = build_features(prepared)
        assert "is_delayed" not in X.columns
    
    def test_actual_delivery_date_not_in_features(self, master_df):
        """Ensure actual delivery date not in features."""
        prepared = prepare_modeling_data(master_df)
        X, _ = build_features(prepared)
        assert "order_delivered_customer_date" not in X.columns
    
    def test_carrier_delivery_date_not_in_features(self, master_df):
        """Ensure carrier delivery date not in features."""
        prepared = prepare_modeling_data(master_df)
        X, _ = build_features(prepared)
        assert "order_delivered_carrier_date" not in X.columns
    
    def test_review_score_not_in_features(self, master_df):
        """Ensure review score not in features."""
        prepared = prepare_modeling_data(master_df)
        X, _ = build_features(prepared)
        assert "review_score" not in X.columns
    
    def test_order_status_not_in_features(self, master_df):
        """Ensure order status not in features."""
        prepared = prepare_modeling_data(master_df)
        X, _ = build_features(prepared)
        assert "order_status" not in X.columns
    
    def test_approved_at_not_in_features(self, master_df):
        """Ensure order_approved_at not in features (conservative)."""
        prepared = prepare_modeling_data(master_df)
        X, _ = build_features(prepared)
        assert "order_approved_at" not in X.columns


if __name__ == "__main__":
    pytest.main([__file__, "-v"])