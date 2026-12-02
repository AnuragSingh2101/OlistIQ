"""
Tests for Agent Orchestrator
"""
import pytest
from unittest.mock import patch, MagicMock

from src.olist_ai.agent.orchestrator import AgentOrchestrator, run_agent
from src.olist_ai.agent.tools import list_tools
from src.olist_ai.config import AGENT_CONFIG


class TestAgentOrchestrator:
    """Test agent orchestrator."""
    
    def test_orchestrator_initialization(self):
        """Test orchestrator initializes correctly."""
        orchestrator = AgentOrchestrator()
        
        assert orchestrator.model == AGENT_CONFIG.OLLAMA_MODEL
        assert orchestrator.max_tool_calls == AGENT_CONFIG.MAX_TOOL_CALLS
        assert orchestrator.fallback_enabled == AGENT_CONFIG.FALLBACK_ENABLED
        assert len(orchestrator.messages) == 1  # System prompt only
        assert orchestrator.messages[0]["role"] == "system"
    
    def test_orchestrator_custom_params(self):
        """Test orchestrator with custom parameters."""
        orchestrator = AgentOrchestrator(
            model="custom-model",
            max_tool_calls=5,
            fallback_enabled=False
        )
        
        assert orchestrator.model == "custom-model"
        assert orchestrator.max_tool_calls == 5
        assert orchestrator.fallback_enabled is False
    
    def test_reset_conversation(self):
        """Test conversation reset."""
        orchestrator = AgentOrchestrator()
        orchestrator.messages.append({"role": "user", "content": "test"})
        orchestrator.messages.append({"role": "assistant", "content": "response"})
        
        orchestrator.reset()
        
        assert len(orchestrator.messages) == 1
        assert orchestrator.messages[0]["role"] == "system"
    
    def test_parse_tool_calls_valid(self):
        """Test parsing valid tool calls."""
        orchestrator = AgentOrchestrator()
        
        response = '''
        TOOL_CALL: {"name": "predict_delivery_risk", "arguments": {"order_ids": ["123"]}}
        TOOL_CALL: {"name": "get_order_details", "arguments": {"order_id": "123"}}
        '''
        
        tool_calls = orchestrator._parse_tool_calls(response)
        
        assert len(tool_calls) == 2
        assert tool_calls[0].name == "predict_delivery_risk"
        assert tool_calls[0].arguments == {"order_ids": ["123"]}
        assert tool_calls[1].name == "get_order_details"
        assert tool_calls[1].arguments == {"order_id": "123"}
    
    def test_parse_tool_calls_invalid_json(self):
        """Test parsing ignores invalid JSON."""
        orchestrator = AgentOrchestrator()
        
        response = '''
        TOOL_CALL: {"name": "predict_delivery_risk", "arguments": {"order_ids": ["123"]}}
        TOOL_CALL: {invalid json}
        TOOL_CALL: {"name": "get_order_details", "arguments": {"order_id": "123"}}
        '''
        
        tool_calls = orchestrator._parse_tool_calls(response)
        
        assert len(tool_calls) == 2
    
    def test_parse_tool_calls_none(self):
        """Test parsing response with no tool calls."""
        orchestrator = AgentOrchestrator()
        
        response = "This is a regular response without tool calls."
        
        tool_calls = orchestrator._parse_tool_calls(response)
        
        assert len(tool_calls) == 0
    
    def test_format_tool_results(self):
        """Test formatting tool results for LLM."""
        orchestrator = AgentOrchestrator()
        
        from src.olist_ai.agent.orchestrator import ToolResult
        results = [
            ToolResult(
                tool_name="predict_delivery_risk",
                success=True,
                result={"predictions": [{"order_id": "123", "risk_probability": 0.8}]}
            ),
            ToolResult(
                tool_name="get_order_details",
                success=False,
                result=None,
                error="Order not found"
            ),
        ]
        
        formatted = orchestrator._format_tool_results(results)
        
        assert "Tool Results" in formatted
        assert "predict_delivery_risk" in formatted
        assert "get_order_details" in formatted
        assert "Order not found" in formatted
    
    @patch("src.olist_ai.agent.orchestrator.ollama.Client")
    def test_check_ollama_available_true(self, mock_client_class):
        """Test Ollama availability check when available."""
        mock_client = MagicMock()
        mock_client.list.return_value = {"models": [{"name": "qwen2.5:3b"}]}
        mock_client_class.return_value = mock_client
        
        orchestrator = AgentOrchestrator()
        assert orchestrator._check_ollama_available() is True
    
    @patch("src.olist_ai.agent.orchestrator.ollama.Client")
    def test_check_ollama_available_false(self, mock_client_class):
        """Test Ollama availability check when not available."""
        mock_client = MagicMock()
        mock_client.list.return_value = {"models": [{"name": "other-model"}]}
        mock_client_class.return_value = mock_client
        
        orchestrator = AgentOrchestrator()
        assert orchestrator._check_ollama_available() is False
    
    @patch("src.olist_ai.agent.orchestrator.ollama.Client")
    def test_check_ollama_exception(self, mock_client_class):
        """Test Ollama availability check handles exceptions."""
        mock_client = MagicMock()
        mock_client.list.side_effect = Exception("Connection refused")
        mock_client_class.return_value = mock_client
        
        orchestrator = AgentOrchestrator()
        assert orchestrator._check_ollama_available() is False


class TestRunAgent:
    """Test run_agent convenience function."""
    
    @patch("src.olist_ai.agent.orchestrator.AgentOrchestrator.run")
    def test_run_agent_calls_orchestrator(self, mock_run):
        """Test run_agent delegates to orchestrator."""
        mock_run.return_value = "Test response"
        
        result = run_agent("Test query")
        
        assert result == "Test response"
        mock_run.assert_called_once_with("Test query")


class TestAgentToolIntegration:
    """Integration tests for agent with tools (mocked)."""
    
    @patch("src.olist_ai.agent.orchestrator.ollama.Client")
    def test_agent_predicts_risk(self, mock_client_class):
        """Test agent can call predict_delivery_risk tool."""
        # Mock Ollama response with tool call
        mock_client = MagicMock()
        mock_client.list.return_value = {"models": [{"name": "qwen2.5:3b"}]}
        mock_client.chat.side_effect = [
            # First call: LLM decides to call tool
            {"message": {"content": 'TOOL_CALL: {"name": "predict_delivery_risk", "arguments": {"order_ids": ["123"]}}'}},
            # Second call: LLM responds with result
            {"message": {"content": "The risk for order 123 is 0.8 (High)"}}
        ]
        mock_client_class.return_value = mock_client
        
        orchestrator = AgentOrchestrator()
        response = orchestrator.run("What's the risk for order 123?")
        
        assert "0.8" in response or "High" in response
        assert mock_client.chat.call_count == 2
    
    @patch("src.olist_ai.agent.orchestrator.ollama.Client")
    def test_agent_multiple_tools(self, mock_client_class):
        """Test agent can call multiple tools in sequence."""
        mock_client = MagicMock()
        mock_client.list.return_value = {"models": [{"name": "qwen2.5:3b"}]}
        mock_client.chat.side_effect = [
            # First: predict risk
            {"message": {"content": 'TOOL_CALL: {"name": "predict_delivery_risk", "arguments": {"order_ids": ["123"]}}'}},
            # Second: explain risk
            {"message": {"content": 'TOOL_CALL: {"name": "explain_order_risk", "arguments": {"order_id": "123"}}'}},
            # Third: final response
            {"message": {"content": "Risk is 0.8. Top factors: estimated_days, customer_state."}}
        ]
        mock_client_class.return_value = mock_client
        
        orchestrator = AgentOrchestrator()
        response = orchestrator.run("What's the risk for order 123 and why?")
        
        assert "0.8" in response
        assert mock_client.chat.call_count == 3
    
    @patch("src.olist_ai.agent.orchestrator.ollama.Client")
    def test_agent_max_tool_calls_limit(self, mock_client_class):
        """Test agent respects max tool calls limit."""
        mock_client = MagicMock()
        mock_client.list.return_value = {"models": [{"name": "qwen2.5:3b"}]}
        # Always return tool calls
        mock_client.chat.return_value = {"message": {"content": 'TOOL_CALL: {"name": "predict_delivery_risk", "arguments": {"order_ids": ["123"]}}'}}
        mock_client_class.return_value = mock_client
        
        orchestrator = AgentOrchestrator(max_tool_calls=2)
        response = orchestrator.run("Test query")
        
        # Should stop after max_tool_calls and give final response
        assert mock_client.chat.call_count <= 3  # 2 tool calls + 1 final


if __name__ == "__main__":
    pytest.main([__file__, "-v"])