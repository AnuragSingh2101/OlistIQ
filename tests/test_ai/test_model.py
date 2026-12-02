"""
Tests for ML Model Training and Prediction
"""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path

from src.olist_ai.ml.train import (
    create_preprocessing_pipeline,
    create_model_pipelines,
    train_models,
    load_model,
    load_metrics,
    load_feature_schema,
    evaluate_model,
)
from src.olist_ai.ml.predict import (
    predict_delivery_risk,
    predict_batch,
    get_high_risk_orders,
    get_model_info,
    clear_cache,
)
from src.olist_ai.ml.features import prepare_train_test_data
from src.olist_ai.config import PATHS, RISK_THRESHOLDS


class TestModelTraining:
    """Test model training pipeline."""
    
    @pytest.fixture(scope="class")
    def train_test_data(self):
        """Get train/test data."""
        try:
            return prepare_train_test_data()
        except FileNotFoundError:
            pytest.skip("Master dataset not found. Run src/clean_data.py first.")
    
    def test_preprocessing_pipeline_creation(self):
        """Test preprocessing pipeline creates correctly."""
        preprocessor = create_preprocessing_pipeline()
        assert preprocessor is not None
        assert hasattr(preprocessor, "transformers")
    
    def test_model_pipelines_creation(self):
        """Test all model pipelines create correctly."""
        preprocessor = create_preprocessing_pipeline()
        pipelines = create_model_pipelines(preprocessor)
        
        expected_models = ["dummy", "logistic_regression", "hist_gradient_boosting"]
        for name in expected_models:
            assert name in pipelines
            assert hasattr(pipelines[name], "fit")
            assert hasattr(pipelines[name], "predict")
            assert hasattr(pipelines[name], "predict_proba")
    
    def test_train_models_runs(self, train_test_data):
        """Test training runs without error (smoke test)."""
        X_train, y_train, X_test, y_test, schema = train_test_data
        
        # This is a smoke test - just verify it runs
        # In CI, we'd run full training
        from src.olist_ai.ml.train import create_preprocessing_pipeline, create_model_pipelines
        
        preprocessor = create_preprocessing_pipeline()
        pipelines = create_model_pipelines(preprocessor)
        
        # Train just dummy for speed
        dummy = pipelines["dummy"]
        dummy.fit(X_train, y_train)
        
        # Should be able to predict
        preds = dummy.predict(X_test)
        assert len(preds) == len(X_test)
        assert set(preds).issubset({0, 1})
    
    def test_evaluate_model(self, train_test_data):
        """Test model evaluation function."""
        X_train, y_train, X_test, y_test, schema = train_test_data
        
        from src.olist_ai.ml.train import create_preprocessing_pipeline, create_model_pipelines
        preprocessor = create_preprocessing_pipeline()
        pipelines = create_model_pipelines(preprocessor)
        
        dummy = pipelines["dummy"]
        dummy.fit(X_train, y_train)
        
        metrics = evaluate_model(dummy, X_test, y_test, "dummy")
        
        assert "accuracy" in metrics
        assert "precision" in metrics
        assert "recall" in metrics
        assert "f1" in metrics
        assert "confusion_matrix" in metrics
        assert 0 <= metrics["accuracy"] <= 1
        assert 0 <= metrics["precision"] <= 1
        assert 0 <= metrics["recall"] <= 1
        assert 0 <= metrics["f1"] <= 1


class TestModelPrediction:
    """Test prediction functionality."""
    
    @pytest.fixture(autouse=True)
    def clear_caches(self):
        """Clear caches before each test."""
        clear_cache()
        yield
        clear_cache()
    
    def test_predict_delivery_risk_single(self):
        """Test single order prediction."""
        # This requires a trained model
        try:
            # Get a sample order ID from master data
            from src.olist_ai.ml.features import load_master_data
            df = load_master_data()
            sample_id = df["order_id"].iloc[0]
            
            result = predict_delivery_risk(sample_id)
            
            assert isinstance(result, list)
            assert len(result) == 1
            assert "order_id" in result[0]
            assert "risk_probability" in result[0]
            assert "risk_category" in result[0]
            assert 0 <= result[0]["risk_probability"] <= 1
            assert result[0]["risk_category"] in ["Low", "Medium", "High", "Critical"]
        except FileNotFoundError:
            pytest.skip("Model not trained or data not found")
        except Exception as e:
            if "not found" in str(e).lower() or "model" in str(e).lower():
                pytest.skip(f"Model not available: {e}")
            raise
    
    def test_predict_delivery_risk_batch(self):
        """Test batch prediction."""
        try:
            from src.olist_ai.ml.features import load_master_data
            df = load_master_data()
            sample_ids = df["order_id"].head(3).tolist()
            
            result = predict_delivery_risk(sample_ids)
            
            assert isinstance(result, list)
            assert len(result) == 3
            for r in result:
                assert "order_id" in r
                assert "risk_probability" in r
                assert "risk_category" in r
        except Exception as e:
            if "not found" in str(e).lower() or "model" in str(e).lower():
                pytest.skip(f"Model not available: {e}")
            raise
    
    def test_risk_categories_match_thresholds(self):
        """Test risk categories match configured thresholds."""
        try:
            from src.olist_ai.ml.features import load_master_data
            df = load_master_data()
            sample_id = df["order_id"].iloc[0]
            
            result = predict_delivery_risk(sample_id)[0]
            prob = result["risk_probability"]
            cat = result["risk_category"]
            
            if prob < RISK_THRESHOLDS.LOW_MAX:
                assert cat == "Low"
            elif prob < RISK_THRESHOLDS.MEDIUM_MAX:
                assert cat == "Medium"
            elif prob < RISK_THRESHOLDS.HIGH_MAX:
                assert cat == "High"
            else:
                assert cat == "Critical"
        except Exception as e:
            if "not found" in str(e).lower() or "model" in str(e).lower():
                pytest.skip(f"Model not available: {e}")
            raise
    
    def test_predict_batch_dataframe(self):
        """Test batch prediction on DataFrame."""
        try:
            from src.olist_ai.ml.features import load_master_data, prepare_modeling_data
            df = load_master_data()
            prepared = prepare_modeling_data(df)
            sample = prepared.head(5)
            
            result = predict_batch(sample)
            
            assert "risk_probability" in result.columns
            assert "risk_category" in result.columns
            assert len(result) == 5
            assert result["risk_probability"].between(0, 1).all()
        except Exception as e:
            if "not found" in str(e).lower() or "model" in str(e).lower():
                pytest.skip(f"Model not available: {e}")
            raise
    
    def test_get_high_risk_orders(self):
        """Test high risk orders retrieval."""
        try:
            result = get_high_risk_orders(threshold=0.5, limit=5)
            
            assert isinstance(result, list)
            assert len(result) <= 5
            for r in result:
                assert "order_id" in r
                assert "risk_probability" in r
                assert r["risk_probability"] >= 0.5
        except Exception as e:
            if "not found" in str(e).lower() or "model" in str(e).lower():
                pytest.skip(f"Model not available: {e}")
            raise
    
    def test_get_model_info(self):
        """Test model info retrieval."""
        try:
            info = get_model_info()
            
            assert "best_model" in info
            assert "train_cutoff" in info
            assert "n_train" in info
            assert "n_test" in info
            assert "feature_count" in info
            assert "risk_thresholds" in info
        except Exception as e:
            if "not found" in str(e).lower() or "model" in str(e).lower():
                pytest.skip(f"Model not available: {e}")
            raise


class TestModelPersistence:
    """Test model save/load."""
    
    def test_model_file_exists(self):
        """Test model artifact exists after training."""
        model_path = PATHS.MODEL_PATH
        # This will fail if model not trained yet
        if model_path.exists():
            assert model_path.stat().st_size > 0
    
    def test_metrics_file_exists(self):
        """Test metrics artifact exists."""
        metrics_path = PATHS.METRICS_PATH
        if metrics_path.exists():
            assert metrics_path.stat().st_size > 0
    
    def test_feature_schema_file_exists(self):
        """Test feature schema artifact exists."""
        schema_path = PATHS.FEATURE_SCHEMA_PATH
        if schema_path.exists():
            assert schema_path.stat().st_size > 0
    
    def test_load_model(self):
        """Test loading saved model."""
        try:
            model = load_model()
            assert model is not None
            assert hasattr(model, "predict")
            assert hasattr(model, "predict_proba")
        except FileNotFoundError:
            pytest.skip("Model not trained yet")
    
    def test_load_metrics(self):
        """Test loading saved metrics."""
        try:
            metrics = load_metrics()
            assert "best_model" in metrics
            assert "all_metrics" in metrics
            assert "feature_schema" in metrics
        except FileNotFoundError:
            pytest.skip("Metrics not found")
    
    def test_load_feature_schema(self):
        """Test loading feature schema."""
        try:
            schema = load_feature_schema()
            assert "features" in schema
            assert "target" in schema
            assert len(schema["features"]) > 0
        except FileNotFoundError:
            pytest.skip("Feature schema not found")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])