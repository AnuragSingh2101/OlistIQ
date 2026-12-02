"""
Agent Orchestrator for OlistIQ AI Copilot

Manages the LLM → Tool → LLM loop with Ollama.
"""
import json
import logging
import time
from typing import List, Dict, Any, Optional, AsyncGenerator
from dataclasses import dataclass

import ollama

from src.olist_ai.config import AGENT_CONFIG
from src.olist_ai.agent.tools import TOOLS, list_tools, get_tool
from src.olist_ai.agent.prompts import SYSTEM_PROMPT, FALLBACK_RESPONSE

logger = logging.getLogger(__name__)


@dataclass
class ToolCall:
    """Represents a tool call from the LLM."""
    name: str
    arguments: Dict[str, Any]
    id: str = ""


@dataclass
class ToolResult:
    """Result of a tool execution."""
    tool_name: str
    success: bool
    result: Any
    error: Optional[str] = None


class AgentOrchestrator:
    """
    Orchestrates the agent loop: LLM decides tool calls → execute → LLM responds.
    """
    
    def __init__(
        self,
        model: str = None,
        base_url: str = None,
        max_tool_calls: int = None,
        fallback_enabled: bool = None
    ):
        self.model = model or AGENT_CONFIG.OLLAMA_MODEL
        self.base_url = base_url or AGENT_CONFIG.OLLAMA_BASE_URL
        self.max_tool_calls = max_tool_calls or AGENT_CONFIG.MAX_TOOL_CALLS
        self.fallback_enabled = fallback_enabled if fallback_enabled is not None else AGENT_CONFIG.FALLBACK_ENABLED
        
        # Initialize Ollama client
        self.client = ollama.Client(host=self.base_url)
        
        # Conversation history
        self.messages: List[Dict[str, Any]] = []
        self._initialize_conversation()
    
    def _initialize_conversation(self):
        """Initialize with system prompt."""
        self.messages = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]
    
    def _check_ollama_available(self) -> bool:
        """Check if Ollama is available and model is loaded."""
        try:
            models = self.client.list()
            model_names = [m["name"] for m in models.get("models", [])]
            return self.model in model_names or f"{self.model}:latest" in model_names
        except Exception as e:
            logger.warning(f"Ollama check failed: {e}")
            return False
    
    def _execute_tool(self, tool_call: ToolCall) -> ToolResult:
        """Execute a single tool call."""
        tool_def = get_tool(tool_call.name)
        if not tool_def:
            return ToolResult(
                tool_name=tool_call.name,
                success=False,
                result=None,
                error=f"Unknown tool: {tool_call.name}"
            )
        
        try:
            # Validate input with Pydantic schema
            input_schema = tool_def["input_schema"]
            validated_input = input_schema(**tool_call.arguments)
            
            # Execute tool function
            tool_func = tool_def["function"]
            result = tool_func(validated_input)
            
            return ToolResult(
                tool_name=tool_call.name,
                success=True,
                result=result.model_dump() if hasattr(result, "model_dump") else result
            )
        except Exception as e:
            logger.error(f"Tool {tool_call.name} execution error: {e}")
            return ToolResult(
                tool_name=tool_call.name,
                success=False,
                result=None,
                error=str(e)
            )
    
    def _parse_tool_calls(self, response: str) -> List[ToolCall]:
        """Parse tool calls from LLM response."""
        tool_calls = []
        
        # Look for tool call markers in response
        # Format: TOOL_CALL: {"name": "...", "arguments": {...}}
        import re
        # Simple approach: find all TOOL_CALL: positions, then extract JSON after each
        # Split by TOOL_CALL: and process each part
        parts = re.split(r'TOOL_CALL:\s*', response)
        
        for part in parts[1:]:  # Skip first part (before first TOOL_CALL:)
            part = part.strip()
            if not part:
                continue
            # Extract JSON object (first balanced braces)
            brace_count = 0
            json_end = -1
            for i, ch in enumerate(part):
                if ch == '{':
                    brace_count += 1
                elif ch == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        json_end = i + 1
                        break
            
            if json_end > 0:
                json_str = part[:json_end]
                try:
                    call_data = json.loads(json_str)
                    tool_calls.append(ToolCall(
                        name=call_data.get("name", ""),
                        arguments=call_data.get("arguments", {}),
                        id=call_data.get("id", "")
                    ))
                except json.JSONDecodeError:
                    continue
        
        return tool_calls
    
    def _format_tool_results(self, results: List[ToolResult]) -> str:
        """Format tool results for LLM context."""
        lines = ["\n## Tool Results:"]
        for r in results:
            if r.success:
                lines.append(f"\n### {r.tool_name} ✓")
                # Truncate large results
                result_str = json.dumps(r.result, default=str, indent=2)
                if len(result_str) > 3000:
                    result_str = result_str[:3000] + "\n... (truncated)"
                lines.append(f"```json\n{result_str}\n```")
            else:
                lines.append(f"\n### {r.tool_name} ✗")
                lines.append(f"Error: {r.error}")
        return "\n".join(lines)
    
    def run(self, user_query: str) -> str:
        """
        Run the agent loop for a single query.
        
        Args:
            user_query: User's question
            
        Returns:
            Final response string
        """
        # Check Ollama availability
        if not self._check_ollama_available():
            if self.fallback_enabled:
                return FALLBACK_RESPONSE
            else:
                return "Error: Ollama not available. Please start Ollama and pull the model."
        
        # Add user message
        self.messages.append({"role": "user", "content": user_query})
        
        tool_call_count = 0
        
        while tool_call_count < self.max_tool_calls:
            # Get LLM response
            try:
                response = self.client.chat(
                    model=self.model,
                    messages=self.messages,
                    options={"temperature": 0.1, "num_predict": 2048}
                )
                assistant_msg = response["message"]["content"]
            except Exception as e:
                logger.error(f"Ollama chat error: {e}")
                if self.fallback_enabled:
                    return FALLBACK_RESPONSE
                return f"Error communicating with LLM: {e}"
            
            # Check for tool calls
            tool_calls = self._parse_tool_calls(assistant_msg)
            
            if not tool_calls:
                # No tool calls - final response
                self.messages.append({"role": "assistant", "content": assistant_msg})
                return assistant_msg
            
            # Execute tool calls
            tool_results = []
            for tc in tool_calls:
                result = self._execute_tool(tc)
                tool_results.append(result)
                tool_call_count += 1
                
                if tool_call_count >= self.max_tool_calls:
                    break
            
            # Add tool results to conversation
            tool_results_text = self._format_tool_results(tool_results)
            self.messages.append({"role": "assistant", "content": assistant_msg})
            self.messages.append({"role": "user", "content": tool_results_text})
        
        # Max tool calls reached - get final response
        try:
            final_response = self.client.chat(
                model=self.model,
                messages=self.messages + [{
                    "role": "user", 
                    "content": "Maximum tool calls reached. Provide your final answer based on the information gathered."
                }],
                options={"temperature": 0.1, "num_predict": 2048}
            )
            return final_response["message"]["content"]
        except Exception as e:
            logger.error(f"Final response error: {e}")
            return "Error generating final response. Please try again."
    
    async def run_stream(self, user_query: str) -> AsyncGenerator[str, None]:
        """
        Run agent with streaming response.
        
        Yields:
            Response chunks as they arrive
        """
        if not self._check_ollama_available():
            if self.fallback_enabled:
                yield FALLBACK_RESPONSE
            else:
                yield "Error: Ollama not available."
            return
        
        self.messages.append({"role": "user", "content": user_query})
        tool_call_count = 0
        
        while tool_call_count < self.max_tool_calls:
            try:
                # Stream response
                stream = self.client.chat(
                    model=self.model,
                    messages=self.messages,
                    options={"temperature": 0.1, "num_predict": 2048},
                    stream=True
                )
                
                full_response = ""
                for chunk in stream:
                    content = chunk["message"]["content"]
                    full_response += content
                    yield content
                
                # Check for tool calls in complete response
                tool_calls = self._parse_tool_calls(full_response)
                
                if not tool_calls:
                    self.messages.append({"role": "assistant", "content": full_response})
                    return
                
                # Execute tools
                tool_results = []
                for tc in tool_calls:
                    result = self._execute_tool(tc)
                    tool_results.append(result)
                    tool_call_count += 1
                    
                    if tool_call_count >= self.max_tool_calls:
                        break
                
                # Add to conversation
                tool_results_text = self._format_tool_results(tool_results)
                self.messages.append({"role": "assistant", "content": full_response})
                self.messages.append({"role": "user", "content": tool_results_text})
                
            except Exception as e:
                logger.error(f"Streaming error: {e}")
                yield f"\n\nError: {e}"
                return
        
        # Max calls - final response
        try:
            stream = self.client.chat(
                model=self.model,
                messages=self.messages + [{
                    "role": "user",
                    "content": "Maximum tool calls reached. Provide final answer."
                }],
                options={"temperature": 0.1, "num_predict": 2048},
                stream=True
            )
            for chunk in stream:
                yield chunk["message"]["content"]
        except Exception as e:
            yield f"\n\nError: {e}"
    
    def reset(self):
        """Reset conversation history."""
        self._initialize_conversation()


def run_agent(query: str, **kwargs) -> str:
    """
    Convenience function to run agent with default settings.
    
    Args:
        query: User query
        **kwargs: Additional orchestrator parameters
        
    Returns:
        Agent response
    """
    orchestrator = AgentOrchestrator(**kwargs)
    return orchestrator.run(query)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test orchestrator
    print("Testing Agent Orchestrator...")
    print(f"Model: {AGENT_CONFIG.OLLAMA_MODEL}")
    print(f"Max tool calls: {AGENT_CONFIG.MAX_TOOL_CALLS}")
    
    # Check Ollama
    try:
        client = ollama.Client(host=AGENT_CONFIG.OLLAMA_BASE_URL)
        models = client.list()
        print(f"Available models: {[m['name'] for m in models.get('models', [])]}")
    except Exception as e:
        print(f"Ollama not available: {e}")
        print("Start with: ollama serve && ollama pull qwen2.5:3b")