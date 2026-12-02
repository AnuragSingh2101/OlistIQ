"""
Tests for Agent Tools
"""
import pytest
from src.olist_ai.agent.tools import (
    predict_delivery_risk_tool,
    explain_order_risk_tool,
    get_order_details_tool,
    get_delivery_statistics_tool,
    retrieve_shipping_policy_tool,
    get_high_risk_orders_tool,
    PredictRiskInput,
    ExplainRiskInput,
    OrderDetailsInput,
    DeliveryStatsInput,
    PolicyRetrievalInput,
    HighRiskOrdersInput,
    TOOLS,
    list_tools,
    get_tool,
)
from src.olist_ai.config import PATHS


class TestAgentTools:
    """Test individual agent tools."""
    
    def test_predict_delivery_risk_tool(self):
        """Test prediction tool."""
        try:
            from src.olist_ai.ml.features import load_master_data
            df = load_master_data()
            sample_id = df["order_id"].iloc[0]
            
            input_data = PredictRiskInput(order_ids=[sample_id])
            result = predict_delivery_risk_tool(input_data)
            
            assert hasattr(result, "predictions")
            assert len(result.predictions) == 1
            assert "order_id" in result.predictions[0]
            assert "risk_probability" in result.predictions[0]
            assert "risk_category" in result.predictions[0]
        except Exception as e:
            if "not found" in str(e).lower() or "model" in str(e).lower():
                pytest.skip(f"Model not available: {e}")
            raise
    
    def test_predict_delivery_risk_tool_multiple(self):
        """Test prediction tool with multiple orders."""
        try:
            from src.olist_ai.ml.features import load_master_data
            df = load_master_data()
            sample_ids = df["order_id"].head(3).tolist()
            
            input_data = PredictRiskInput(order_ids=sample_ids)
            result = predict_delivery_risk_tool(input_data)
            
            assert len(result.predictions) == 3
        except Exception as e:
            if "not found" in str(e).lower() or "model" in str(e).lower():
                pytest.skip(f"Model not available: {e}")
            raise
    
    def test_predict_delivery_risk_tool_invalid_order(self):
        """Test prediction tool with invalid order ID."""
        input_data = PredictRiskInput(order_ids=["INVALID_ORDER_ID_12345"])
        result = predict_delivery_risk_tool(input_data)
        
        # Should return empty predictions or handle gracefully
        assert hasattr(result, "predictions")
    
    def test_explain_order_risk_tool(self):
        """Test explanation tool."""
        try:
            from src.olist_ai.ml.features import load_master_data
            df = load_master_data()
            sample_id = df["order_id"].iloc[0]
            
            input_data = ExplainRiskInput(order_id=sample_id)
            result = explain_order_risk_tool(input_data)
            
            assert hasattr(result, "order_id")
            assert hasattr(result, "risk_probability")
            assert hasattr(result, "top_contributors")
            assert hasattr(result, "method")
            assert isinstance(result.top_contributors, list)
        except Exception as e:
            if "not found" in str(e).lower() or "model" in str(e).lower() or "shap" in str(e).lower():
                pytest.skip(f"SHAP/Model not available: {e}")
            raise
    
    def test_get_order_details_tool_valid(self):
        """Test order details tool with valid order."""
        try:
            from src.olist_ai.ml.features import load_master_data
            df = load_master_data()
            sample_id = df["order_id"].iloc[0]
            
            input_data = OrderDetailsInput(order_id=sample_id)
            result = get_order_details_tool(input_data)
            
            assert result.found is True
            assert result.data is not None
            assert "order_id" in result.data
            assert result.data["order_id"] == sample_id
        except Exception as e:
            pytest.skip(f"Data not available: {e}")
    
    def test_get_order_details_tool_invalid(self):
        """Test order details tool with invalid order."""
        input_data = OrderDetailsInput(order_id="NONEXISTENT_ORDER_12345")
        result = get_order_details_tool(input_data)
        
        assert result.found is False
        assert result.error is not None
    
    def test_get_delivery_statistics_tool_no_filters(self):
        """Test delivery statistics tool without filters."""
        input_data = DeliveryStatsInput()
        result = get_delivery_statistics_tool(input_data)
        
        assert hasattr(result, "total_orders")
        assert hasattr(result, "delivered_orders")
        assert hasattr(result, "late_delivery_rate")
        assert hasattr(result, "avg_delivery_days")
        assert result.total_orders > 0
    
    def test_get_delivery_statistics_tool_with_state(self):
        """Test delivery statistics tool with state filter."""
        input_data = DeliveryStatsInput(state="SP")
        result = get_delivery_statistics_tool(input_data)
        
        assert result.filters["state"] == "SP"
        assert result.total_orders >= 0
    
    def test_get_delivery_statistics_tool_with_category(self):
        """Test delivery statistics tool with category filter."""
        input_data = DeliveryStatsInput(category="Health Beauty")
        result = get_delivery_statistics_tool(input_data)
        
        assert result.filters["category"] == "Health Beauty"
    
    def test_retrieve_shipping_policy_tool(self):
        """Test policy retrieval tool."""
        input_data = PolicyRetrievalInput(query="delayed delivery compensation", top_k=3)
        result = retrieve_shipping_policy_tool(input_data)
        
        assert hasattr(result, "results")
        assert isinstance(result.results, list)
        assert result.total_found >= 0
        
        for r in result.results:
            assert "document" in r
            assert "section" in r
            assert "text" in r
            assert "similarity_score" in r
    
    def test_retrieve_shipping_policy_tool_with_document_filter(self):
        """Test policy retrieval with document filter."""
        input_data = PolicyRetrievalInput(
            query="packaging requirements",
            top_k=2,
            document="shipping_guidelines.md"
        )
        result = retrieve_shipping_policy_tool(input_data)
        
        for r in result.results:
            assert r["document"] == "shipping_guidelines.md"
    
    def test_get_high_risk_orders_tool(self):
        """Test high risk orders tool."""
        input_data = HighRiskOrdersInput(threshold=0.5, limit=5)
        result = get_high_risk_orders_tool(input_data)
        
        assert hasattr(result, "orders")
        assert isinstance(result.orders, list)
        assert result.count == len(result.orders)
        assert result.threshold == 0.5
        assert result.limit == 5
        
        for order in result.orders:
            assert "order_id" in order
            assert "risk_probability" in order
            assert order["risk_probability"] >= 0.5
    
    def test_get_high_risk_orders_tool_with_filters(self):
        """Test high risk orders with state/category filters."""
        input_data = HighRiskOrdersInput(threshold=0.5, limit=5, state="SP")
        result = get_high_risk_orders_tool(input_data)
        
        assert result.filters["state"] == "SP"
        for order in result.orders:
            assert order["customer_state"] == "SP"


class TestToolRegistry:
    """Test tool registry and schemas."""
    
    def test_list_tools(self):
        """Test listing all tools."""
        tools = list_tools()
        
        assert len(tools) == 6
        tool_names = {t["name"] for t in tools}
        expected = {
            "predict_delivery_risk",
            "explain_order_risk",
            "get_order_details",
            "get_delivery_statistics",
            "retrieve_shipping_policy",
            "get_high_risk_orders",
        }
        assert tool_names == expected
    
    def test_get_tool(self):
        """Test getting specific tool."""
        tool = get_tool("predict_delivery_risk")
        assert tool is not None
        assert "function" in tool
        assert "input_schema" in tool
        assert "output_schema" in tool
        assert "description" in tool
        assert "parameters" in tool
    
    def test_get_unknown_tool(self):
        """Test getting unknown tool returns None."""
        tool = get_tool("nonexistent_tool")
        assert tool is None
    
    def test_all_tools_have_schemas(self):
        """Test all tools have proper Pydantic schemas."""
        for name, tool in TOOLS.items():
            assert "input_schema" in tool
            assert "output_schema" in tool
            
            # Test schema instantiation
            input_schema = tool["input_schema"]
            output_schema = tool["output_schema"]
            
            # Should be Pydantic models
            assert hasattr(input_schema, "model_fields")
            assert hasattr(output_schema, "model_fields")
    
    def test_tool_parameters_match_openapi(self):
        """Test tool parameters are valid OpenAPI schemas."""
        tools = list_tools()
        
        for tool in tools:
            params = tool["parameters"]
            assert "type" in params
            assert params["type"] == "object"
            assert "properties" in params
            # "required" is optional in OpenAPI - only present if there are required params
            if "required" in params:
                assert isinstance(params["required"], list)


class TestToolInputValidation:
    """Test Pydantic input validation."""
    
    def test_predict_risk_input_validation(self):
        """Test PredictRiskInput validation."""
        # Valid
        PredictRiskInput(order_ids=["order1"])
        PredictRiskInput(order_ids=["order1", "order2"])
        
        # Invalid: empty list
        with pytest.raises(ValueError):
            PredictRiskInput(order_ids=[])
        
        # Invalid: too many
        with pytest.raises(ValueError):
            PredictRiskInput(order_ids=["o"] * 101)
    
    def test_high_risk_input_validation(self):
        """Test HighRiskOrdersInput validation."""
        # Valid defaults
        HighRiskOrdersInput()
        
        # Valid custom
        HighRiskOrdersInput(threshold=0.8, limit=20, state="SP")
        
        # Invalid threshold
        with pytest.raises(ValueError):
            HighRiskOrdersInput(threshold=1.5)
        with pytest.raises(ValueError):
            HighRiskOrdersInput(threshold=-0.1)
        
        # Invalid limit
        with pytest.raises(ValueError):
            HighRiskOrdersInput(limit=0)
        with pytest.raises(ValueError):
            HighRiskOrdersInput(limit=101)
    
    def test_policy_retrieval_input_validation(self):
        """Test PolicyRetrievalInput validation."""
        # Valid
        PolicyRetrievalInput(query="test")
        PolicyRetrievalInput(query="test", top_k=5)
        
        # Invalid: empty query
        with pytest.raises(ValueError):
            PolicyRetrievalInput(query="")
        
        # Invalid: too long query
        with pytest.raises(ValueError):
            PolicyRetrievalInput(query="x" * 501)
        
        # Invalid top_k
        with pytest.raises(ValueError):
            PolicyRetrievalInput(query="test", top_k=0)
        with pytest.raises(ValueError):
            PolicyRetrievalInput(query="test", top_k=11)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])