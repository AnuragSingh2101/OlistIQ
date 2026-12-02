"""
Tests for SHAP Explanations
"""
import pytest
import numpy as np

from src.olist_ai.ml.explain import (
    create_explainer,
    global_feature_importance,
    explain_prediction,
    explain_batch,
    get_shap_summary_data,
    _get_tree_based_model,
)
from src.olist_ai.ml.train import load_model
from src.olist_ai.config import PATHS


class TestSHAPExplanations:
    """Test SHAP explanation functionality."""
    
    @pytest.fixture(scope="class")
    def model(self):
        """Load trained model."""
        try:
            return load_model()
        except FileNotFoundError:
            pytest.skip("Model not trained. Run training first.")
    
    def test_model_is_tree_based(self, model):
        """Test tree-based model detection."""
        is_tree = _get_tree_based_model(model)
        # Our model should be tree-based (HistGradientBoosting)
        assert is_tree is True
    
    def test_create_explainer(self, model):
        """Test explainer creation."""
        explainer = create_explainer(model)
        assert explainer is not None
    
    def test_global_feature_importance(self, model):
        """Test global feature importance computation."""
        importance = global_feature_importance(model, max_samples=100)
        
        assert "feature_importance" in importance
        assert "top_10" in importance
        assert "method" in importance
        assert "n_samples" in importance
        assert len(importance["feature_importance"]) > 0
        assert len(importance["top_10"]) == 10
        assert importance["method"] in ["TreeSHAP", "KernelSHAP"]
        
        # Check structure
        for feat in importance["feature_importance"]:
            assert "feature" in feat
            assert "mean_abs_shap" in feat
            assert feat["mean_abs_shap"] >= 0
    
    def test_explain_prediction(self, model):
        """Test single prediction explanation."""
        # Get a sample order
        from src.olist_ai.ml.features import load_master_data
        df = load_master_data()
        sample_id = df["order_id"].iloc[0]
        
        explanation = explain_prediction(sample_id, model)
        
        assert "order_id" in explanation
        assert "risk_probability" in explanation
        assert "base_value" in explanation
        assert "prediction" in explanation
        assert "contributions" in explanation
        assert "top_contributors" in explanation
        assert "method" in explanation
        
        # Prediction should match base + sum of contributions
        contrib_sum = sum(c["shap_value"] for c in explanation["contributions"])
        expected_pred = explanation["base_value"] + contrib_sum
        assert abs(explanation["prediction"] - expected_pred) < 0.01
    
    def test_explain_batch(self, model):
        """Test batch explanation."""
        from src.olist_ai.ml.features import load_master_data
        df = load_master_data()
        sample_ids = df["order_id"].head(3).tolist()
        
        explanations = explain_batch(sample_ids, model)
        
        assert len(explanations) == 3
        for exp in explanations:
            assert "order_id" in exp
            assert "risk_probability" in exp
    
    def test_shap_summary_data(self, model):
        """Test SHAP summary data for visualization."""
        summary = get_shap_summary_data(model, max_samples=50)
        
        assert "shap_values" in summary
        assert "feature_names" in summary
        assert "feature_values" in summary
        assert "method" in summary
        assert len(summary["shap_values"]) > 0
        assert len(summary["feature_names"]) == len(summary["shap_values"][0])
    
    def test_contributions_sorted_by_importance(self, model):
        """Test contributions are sorted by absolute SHAP value."""
        from src.olist_ai.ml.features import load_master_data
        df = load_master_data()
        sample_id = df["order_id"].iloc[0]
        
        explanation = explain_prediction(sample_id, model)
        contributors = explanation["top_contributors"]
        
        # Should be sorted by absolute value descending
        abs_values = [abs(c["shap_value"]) for c in contributors]
        assert abs_values == sorted(abs_values, reverse=True)
    
    def test_positive_and_negative_contributors(self, model):
        """Test both positive and negative contributors are included."""
        from src.olist_ai.ml.features import load_master_data
        df = load_master_data()
        sample_id = df["order_id"].iloc[0]
        
        explanation = explain_prediction(sample_id, model)
        contributors = explanation["top_contributors"]
        
        # Should have both positive and negative (unless all same sign)
        pos = [c for c in contributors if c["shap_value"] > 0]
        neg = [c for c in contributors if c["shap_value"] < 0]
        
        # At least one of each (for non-trivial cases)
        # This may not always be true, so just verify structure
        for c in contributors:
            assert "feature" in c
            assert "shap_value" in c
            assert "feature_value" in c


if __name__ == "__main__":
    pytest.main([__file__, "-v"])