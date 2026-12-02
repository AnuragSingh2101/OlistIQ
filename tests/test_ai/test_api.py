"""
Tests for FastAPI Endpoints
"""
import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock, AsyncMock

from src.olist_ai.api.main import app
from src.olist_ai.api.routes import check_model_loaded
from src.olist_ai.api.schemas import RiskCategory


# Override the model check dependency for testing
async def mock_check_model_loaded():
    return None

app.dependency_overrides[check_model_loaded] = mock_check_model_loaded

client = TestClient(app)


class TestHealthEndpoint:
    """Test /health endpoint."""
    
    def test_health_endpoint_exists(self):
        """Test health endpoint returns 200."""
        response = client.get("/api/v1/health")
        assert response.status_code == 200
    
    def test_health_response_structure(self):
        """Test health response has correct structure."""
        response = client.get("/api/v1/health")
        data = response.json()
        
        assert "status" in data
        assert "service" in data
        assert "version" in data
        assert "model_loaded" in data
        assert "timestamp" in data


class TestPredictEndpoint:
    """Test /predict endpoint."""
    
    @patch("src.olist_ai.api.routes.get_model_info")
    @patch("src.olist_ai.api.routes.predict_delivery_risk")
    def test_predict_single_order(self, mock_predict, mock_model_info):
        """Test prediction for single order."""
        mock_predict.return_value = [{
            "order_id": "test123",
            "risk_probability": 0.75,
            "risk_category": "High",
            "risk_thresholds": {"low_max": 0.3, "medium_max": 0.7, "high_max": 0.9}
        }]
        mock_model_info.return_value = {"best_model": "hist_gradient_boosting"}
        
        response = client.post("/api/v1/predict", json={"order_ids": ["test123"]})
        
        assert response.status_code == 200
        data = response.json()
        assert len(data["predictions"]) == 1
        assert data["predictions"][0]["order_id"] == "test123"
        assert data["predictions"][0]["risk_probability"] == 0.75
        assert data["predictions"][0]["risk_category"] == "High"
    
    def test_predict_multiple_orders(self):
        """Test prediction for multiple orders."""
        with patch("src.olist_ai.api.routes.predict_delivery_risk") as mock_predict, \
             patch("src.olist_ai.api.routes.get_model_info") as mock_model_info:
            
            mock_predict.return_value = [
                {"order_id": "1", "risk_probability": 0.2, "risk_category": "Low", "risk_thresholds": {}},
                {"order_id": "2", "risk_probability": 0.8, "risk_category": "High", "risk_thresholds": {}},
            ]
            mock_model_info.return_value = {}
            
            response = client.post("/api/v1/predict", json={"order_ids": ["1", "2"]})
            
            assert response.status_code == 200
            data = response.json()
            assert len(data["predictions"]) == 2
    
    def test_predict_empty_order_ids(self):
        """Test prediction with empty order_ids fails validation."""
        response = client.post("/api/v1/predict", json={"order_ids": []})
        assert response.status_code == 422
    
    def test_predict_too_many_orders(self):
        """Test prediction with too many order_ids fails validation."""
        response = client.post("/api/v1/predict", json={"order_ids": ["o"] * 101})
        assert response.status_code == 422


class TestOrderDetailEndpoint:
    """Test /orders/{order_id} endpoint."""
    
    @patch("src.olist_ai.api.routes.load_master_data")
    def test_get_order_found(self, mock_load):
        """Test getting existing order."""
        import pandas as pd
        from datetime import datetime
        
        mock_df = pd.DataFrame([{
            "order_id": "test123",
            "customer_id": "cust1",
            "order_status": "delivered",
            "order_purchase_timestamp": datetime(2017, 1, 1),
            "total_payment_value": 100.0,
        }])
        mock_load.return_value = mock_df
        
        response = client.get("/api/v1/orders/test123")
        
        assert response.status_code == 200
        data = response.json()
        assert data["found"] is True
        assert data["order_id"] == "test123"
        assert data["data"]["customer_id"] == "cust1"
    
    @patch("src.olist_ai.api.routes.load_master_data")
    def test_get_order_not_found(self, mock_load):
        """Test getting non-existent order."""
        import pandas as pd
        mock_df = pd.DataFrame([{"order_id": "other"}])
        mock_load.return_value = mock_df
        
        response = client.get("/api/v1/orders/nonexistent")
        
        assert response.status_code == 200
        data = response.json()
        assert data["found"] is False
        assert data["error"] == "Order not found"


class TestHighRiskEndpoint:
    """Test /orders/high-risk endpoint."""
    
    @patch("src.olist_ai.api.routes.get_high_risk_orders")
    def test_get_high_risk_defaults(self, mock_high_risk):
        """Test high-risk with default parameters."""
        mock_high_risk.return_value = [{
            "order_id": "1",
            "customer_id": "c1",
            "customer_state": "SP",
            "primary_category": "Cat1",
            "order_purchase_timestamp": "2017-01-01",
            "order_estimated_delivery_date": "2017-01-10",
            "total_payment_value": 100.0,
            "items_count": 1,
            "risk_probability": 0.9,
            "risk_category": "Critical"
        }]
        
        response = client.get("/api/v1/orders/high-risk")
        
        # Debug: print response if fails
        if response.status_code != 200:
            print(f"Response status: {response.status_code}")
            print(f"Response body: {response.text}")
        
        assert response.status_code == 200, f"Expected 200, got {response.status_code}: {response.text}"
        data = response.json()
        assert data["threshold"] == 0.7
        assert data["limit"] == 10
        assert len(data["orders"]) == 1
    
    @patch("src.olist_ai.api.routes.get_high_risk_orders")
    def test_get_high_risk_custom_params(self, mock_high_risk):
        """Test high-risk with custom parameters."""
        mock_high_risk.return_value = []
        
        response = client.get("/api/v1/orders/high-risk?threshold=0.8&limit=5&state=RJ")
        
        if response.status_code != 200:
            print(f"Response status: {response.status_code}")
            print(f"Response body: {response.text}")
        
        assert response.status_code == 200, f"Expected 200, got {response.status_code}: {response.text}"
        data = response.json()
        assert data["threshold"] == 0.8
        assert data["limit"] == 5
        assert data["filters"]["state"] == "RJ"
    
    def test_get_high_risk_invalid_threshold(self):
        """Test high-risk with invalid threshold."""
        response = client.get("/api/v1/orders/high-risk?threshold=1.5")
        print(f"Response status: {response.status_code}")
        print(f"Response body: {response.text}")
        assert response.status_code == 422, f"Expected 422, got {response.status_code}: {response.text}"


class TestExplainEndpoint:
    """Test /explain/{order_id} endpoint."""
    
    @patch("src.olist_ai.api.routes.explain_prediction")
    def test_explain_order(self, mock_explain):
        """Test explanation endpoint."""
        mock_explain.return_value = {
            "order_id": "test123",
            "risk_probability": 0.75,
            "base_value": 0.1,
            "prediction": 0.75,
            "top_contributors": [
                {"feature": "estimated_days", "shap_value": 0.3, "feature_value": 20},
                {"feature": "customer_state", "shap_value": 0.2, "feature_value": "RR"}
            ],
            "method": "TreeSHAP"
        }
        
        response = client.post("/api/v1/explain/test123")
        
        assert response.status_code == 200
        data = response.json()
        assert data["order_id"] == "test123"
        assert data["risk_probability"] == 0.75
        assert len(data["top_contributors"]) == 2


class TestCopilotChatEndpoint:
    """Test /copilot/chat endpoint."""
    
    @patch("src.olist_ai.api.routes.run_agent")
    def test_chat_endpoint(self, mock_run_agent):
        """Test chat endpoint."""
        mock_run_agent.return_value = "The risk for order 123 is high because..."
        
        response = client.post("/api/v1/copilot/chat", json={
            "message": "What's the risk for order 123?",
            "session_id": "test_session"
        })
        
        assert response.status_code == 200
        data = response.json()
        assert "response" in data
        assert "session_id" in data
        assert "tools_used" in data
        assert data["session_id"] == "test_session"
    
    def test_chat_empty_message(self):
        """Test chat with empty message fails validation."""
        response = client.post("/api/v1/copilot/chat", json={"message": ""})
        assert response.status_code == 422


class TestMetricsEndpoint:
    """Test /metrics endpoint."""
    
    @patch("src.olist_ai.api.routes.get_model_info")
    def test_metrics_endpoint(self, mock_model_info):
        """Test metrics endpoint."""
        mock_model_info.return_value = {
            "best_model": "hist_gradient_boosting",
            "train_cutoff": "2017-10-01",
            "n_train": 80000,
            "n_test": 20000,
            "test_metrics": {"accuracy": 0.85, "roc_auc": 0.92},
            "feature_count": 14,
            "risk_thresholds": {"low_max": 0.3, "medium_max": 0.7, "high_max": 0.9}
        }
        
        response = client.get("/api/v1/metrics")
        
        assert response.status_code == 200
        data = response.json()
        assert data["best_model"] == "hist_gradient_boosting"
        assert data["n_train"] == 80000


class TestStatisticsEndpoint:
    """Test /statistics/delivery endpoint."""
    
    @patch("src.olist_ai.api.routes.get_delivery_statistics_tool")
    def test_delivery_statistics(self, mock_stats):
        """Test delivery statistics endpoint."""
        mock_stats.return_value = MagicMock(
            filters={},
            total_orders=1000,
            delivered_orders=950,
            late_delivery_rate=5.2,
            avg_delivery_days=12.3,
            avg_estimated_days=10.0,
            by_state=[],
            by_category=[]
        )
        
        response = client.post("/api/v1/statistics/delivery", json={})
        
        assert response.status_code == 200
        data = response.json()
        assert data["total_orders"] == 1000
        assert data["late_delivery_rate"] == 5.2


class TestPolicyEndpoint:
    """Test /policy/retrieve endpoint."""
    
    @patch("src.olist_ai.api.routes.retrieve_shipping_policy_tool")
    def test_policy_retrieval(self, mock_policy):
        """Test policy retrieval endpoint."""
        mock_policy.return_value = MagicMock(
            query="delayed delivery",
            results=[{
                "document": "delivery_policy.md",
                "section": "Delay Compensation",
                "text": "Compensation for delays...",
                "similarity_score": 0.85,
                "chunk_id": "chunk1"
            }],
            total_found=1
        )
        
        response = client.post("/api/v1/policy/retrieve", json={
            "query": "delayed delivery",
            "top_k": 3
        })
        
        assert response.status_code == 200
        data = response.json()
        assert data["query"] == "delayed delivery"
        assert len(data["results"]) == 1


class TestRootEndpoint:
    """Test root endpoint."""
    
    def test_root_endpoint(self):
        """Test root endpoint returns info."""
        response = client.get("/")
        
        assert response.status_code == 200
        data = response.json()
        assert data["service"] == "OlistIQ AI API"
        assert "docs" in data


class TestAdminEndpoints:
    """Test admin endpoints."""
    
    @patch("src.olist_ai.api.main.get_model")
    @patch("src.olist_ai.api.main.get_retriever")
    def test_warmup_endpoint(self, mock_retriever, mock_model):
        """Test warmup endpoint."""
        mock_model.return_value = MagicMock()
        mock_retriever.return_value = MagicMock(chunks=[1, 2, 3])
        
        response = client.post("/api/v1/admin/warmup")
        
        assert response.status_code == 200
        data = response.json()
        assert "model" in data
        assert "rag" in data
    
    def test_clear_cache_endpoint(self):
        """Test clear cache endpoint."""
        with patch("src.olist_ai.api.main.clear_cache") as mock_clear:
            response = client.post("/api/v1/admin/clear-cache")
            
            assert response.status_code == 200
            mock_clear.assert_called_once()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])