"""
Agent Evaluation for OlistIQ AI

Evaluates the AI agent's tool selection, execution, and answer quality.
"""
import json
import logging
from pathlib import Path
from typing import Dict, List, Any
from dataclasses import dataclass, asdict

from src.olist_ai.agent.orchestrator import run_agent
from src.olist_ai.agent.tools import list_tools

logger = logging.getLogger(__name__)


@dataclass
class TestCase:
    """Single test case for agent evaluation."""
    id: str
    question: str
    expected_tools: List[str]  # Tools that should be called
    expected_answer_contains: List[str]  # Keywords/phrases expected in answer
    category: str  # prediction, explanation, statistics, policy, multi-tool


# Test cases covering all 6 tools and multi-tool scenarios
TEST_CASES = [
    # Single tool: predict_delivery_risk
    TestCase(
        id="agent_001",
        question="What's the delivery risk for order 00001?",
        expected_tools=["predict_delivery_risk"],
        expected_answer_contains=["risk_probability", "risk_category", "order"],
        category="prediction"
    ),
    TestCase(
        id="agent_002",
        question="Predict late delivery probability for orders 00001, 00002, 00003",
        expected_tools=["predict_delivery_risk"],
        expected_answer_contains=["risk_probability", "00001", "00002", "00003"],
        category="prediction"
    ),
    
    # Single tool: explain_order_risk
    TestCase(
        id="agent_003",
        question="Why is order 00001 predicted to be high risk?",
        expected_tools=["explain_order_risk"],
        expected_answer_contains=["contributor", "feature", "SHAP", "risk"],
        category="explanation"
    ),
    
    # Single tool: get_order_details
    TestCase(
        id="agent_004",
        question="Show me the details for order 00001",
        expected_tools=["get_order_details"],
        expected_answer_contains=["order_id", "customer", "order_purchase", "total_payment"],
        category="lookup"
    ),
    
    # Single tool: get_delivery_statistics
    TestCase(
        id="agent_005",
        question="What's the historical late delivery rate for São Paulo?",
        expected_tools=["get_delivery_statistics"],
        expected_answer_contains=["late_delivery_rate", "SP", "São Paulo", "percent"],
        category="statistics"
    ),
    TestCase(
        id="agent_006",
        question="Compare delivery performance between SP and RR states",
        expected_tools=["get_delivery_statistics"],
        expected_answer_contains=["SP", "RR", "late_delivery_rate", "avg_delivery_days"],
        category="statistics"
    ),
    TestCase(
        id="agent_007",
        question="What's the average delivery time for Health & Beauty category?",
        expected_tools=["get_delivery_statistics"],
        expected_answer_contains=["Health", "Beauty", "avg_delivery_days", "category"],
        category="statistics"
    ),
    
    # Single tool: retrieve_shipping_policy
    TestCase(
        id="agent_008",
        question="What does the policy say about compensation for delayed deliveries?",
        expected_tools=["retrieve_shipping_policy"],
        expected_answer_contains=["compensation", "delayed", "delivery", "policy", "freight refund"],
        category="policy"
    ),
    TestCase(
        id="agent_009",
        question="What are the packaging requirements for fragile items?",
        expected_tools=["retrieve_shipping_policy"],
        expected_answer_contains=["fragile", "packaging", "bubble wrap", "double box"],
        category="policy"
    ),
    TestCase(
        id="agent_010",
        question="How long do I have to return an item?",
        expected_tools=["retrieve_shipping_policy"],
        expected_answer_contains=["return", "30 days", "window", "delivery"],
        category="policy"
    ),
    
    # Single tool: get_high_risk_orders
    TestCase(
        id="agent_011",
        question="Show me the 10 highest risk orders",
        expected_tools=["get_high_risk_orders"],
        expected_answer_contains=["high risk", "order", "probability", "10"],
        category="operations"
    ),
    TestCase(
        id="agent_012",
        question="Which orders in Rio de Janeiro have the highest delivery risk?",
        expected_tools=["get_high_risk_orders"],
        expected_answer_contains=["RJ", "Rio de Janeiro", "risk", "order"],
        category="operations"
    ),
    
    # Multi-tool: prediction + explanation
    TestCase(
        id="agent_013",
        question="What's the risk for order 00001 and why?",
        expected_tools=["predict_delivery_risk", "explain_order_risk"],
        expected_answer_contains=["risk_probability", "risk_category", "contributor", "feature"],
        category="multi-tool"
    ),
    
    # Multi-tool: order details + prediction
    TestCase(
        id="agent_014",
        question="Get details for order 00001 and predict its delivery risk",
        expected_tools=["get_order_details", "predict_delivery_risk"],
        expected_answer_contains=["order_id", "customer", "risk_probability", "risk_category"],
        category="multi-tool"
    ),
    
    # Multi-tool: statistics + policy
    TestCase(
        id="agent_015",
        question="What's the late delivery rate for remote regions and what does policy say about compensation?",
        expected_tools=["get_delivery_statistics", "retrieve_shipping_policy"],
        expected_answer_contains=["late_delivery_rate", "remote", "compensation", "freight refund"],
        category="multi-tool"
    ),
    
    # Multi-tool: high risk orders + explanation
    TestCase(
        id="agent_016",
        question="Show me top 5 high risk orders and explain the first one",
        expected_tools=["get_high_risk_orders", "explain_order_risk"],
        expected_answer_contains=["high risk", "order", "contributor", "feature", "SHAP"],
        category="multi-tool"
    ),
    
    # Edge cases
    TestCase(
        id="agent_017",
        question="What's the risk for order NONEXISTENT123?",
        expected_tools=["predict_delivery_risk"],
        expected_answer_contains=["not found", "error", "order"],
        category="edge-case"
    ),
    
    TestCase(
        id="agent_018",
        question="What's the average delivery time?",  # No filters
        expected_tools=["get_delivery_statistics"],
        expected_answer_contains=["avg_delivery_days", "late_delivery_rate", "total_orders"],
        category="statistics"
    ),
    
    TestCase(
        id="agent_019",
        question="Tell me about seller performance metrics",
        expected_tools=["retrieve_shipping_policy"],
        expected_answer_contains=["seller", "performance", "metric", "On-Time Shipping", "Order Defect Rate"],
        category="policy"
    ),
    
    TestCase(
        id="agent_020",
        question="Compare late delivery rates: SP vs RJ vs RR",
        expected_tools=["get_delivery_statistics"],
        expected_answer_contains=["SP", "RJ", "RR", "late_delivery_rate", "compare"],
        category="statistics"
    ),
]


def evaluate_agent() -> Dict[str, Any]:
    """
    Run agent evaluation on test cases.
    
    Returns:
        Evaluation metrics dictionary
    """
    results = []
    
    for tc in TEST_CASES:
        logger.info(f"Evaluating {tc.id}: {tc.question[:60]}...")
        
        # Run agent
        try:
            response = run_agent(tc.question)
        except Exception as e:
            logger.error(f"Agent error for {tc.id}: {e}")
            response = f"ERROR: {e}"
        
        # Check tool usage (simple heuristic: look for tool names in response)
        tools_used = []
        for tool_name in ["predict_delivery_risk", "explain_order_risk", "get_order_details",
                          "get_delivery_statistics", "retrieve_shipping_policy", "get_high_risk_orders"]:
            if tool_name in response:
                tools_used.append(tool_name)
        
        # Check expected tools called
        expected_tools = set(tc.expected_tools)
        used_tools = set(tools_used)
        tools_correct = expected_tools.issubset(used_tools)
        tools_precision = len(expected_tools & used_tools) / len(used_tools) if used_tools else 0
        tools_recall = len(expected_tools & used_tools) / len(expected_tools) if expected_tools else 1.0
        
        # Check answer content
        answer_lower = response.lower()
        content_hits = sum(1 for kw in tc.expected_answer_contains if kw.lower() in answer_lower)
        content_recall = content_hits / len(tc.expected_answer_contains) if tc.expected_answer_contains else 1.0
        
        # Check for unsupported claims (simple heuristic)
        unsupported_indicators = [
            "i don't have access", "i cannot", "as an ai", "i'm not able",
            "i don't know", "unable to", "cannot access"
        ]
        unsupported_count = sum(1 for ind in unsupported_indicators if ind in answer_lower)
        
        # Check for hallucinated order IDs (orders not in expected)
        import re
        order_ids_found = re.findall(r'\b[0-9a-f]{8,}\b|\b\d{5,}\b', response)
        # This is a rough check - in reality would validate against DB
        
        result = {
            "id": tc.id,
            "question": tc.question,
            "category": tc.category,
            "expected_tools": tc.expected_tools,
            "tools_used": tools_used,
            "tools_correct": tools_correct,
            "tools_precision": tools_precision,
            "tools_recall": tools_recall,
            "content_recall": content_recall,
            "unsupported_claims": unsupported_count,
            "response_length": len(response),
            "response_preview": response[:200]
        }
        results.append(result)
    
    # Aggregate metrics
    total = len(results)
    
    # Tool selection accuracy
    tool_correct_count = sum(1 for r in results if r["tools_correct"])
    tool_selection_accuracy = tool_correct_count / total
    
    # Tool precision/recall
    avg_tool_precision = sum(r["tools_precision"] for r in results) / total
    avg_tool_recall = sum(r["tools_recall"] for r in results) / total
    
    # Content correctness
    avg_content_recall = sum(r["content_recall"] for r in results) / total
    
    # Unsupported claim rate
    total_unsupported = sum(r["unsupported_claims"] for r in results)
    unsupported_claim_rate = total_unsupported / total
    
    # Execution success (no errors)
    execution_success = sum(1 for r in results if "ERROR" not in r["response_preview"]) / total
    
    # Per-category breakdown
    categories = {}
    for r in results:
        cat = r["category"]
        if cat not in categories:
            categories[cat] = {"total": 0, "tool_correct": 0, "content_recall": []}
        categories[cat]["total"] += 1
        if r["tools_correct"]:
            categories[cat]["tool_correct"] += 1
        categories[cat]["content_recall"].append(r["content_recall"])
    
    category_metrics = {}
    for cat, data in categories.items():
        category_metrics[cat] = {
            "tool_selection_accuracy": data["tool_correct"] / data["total"],
            "avg_content_recall": sum(data["content_recall"]) / len(data["content_recall"])
        }
    
    metrics = {
        "total_cases": total,
        "tool_selection_accuracy": tool_selection_accuracy,
        "avg_tool_precision": avg_tool_precision,
        "avg_tool_recall": avg_tool_recall,
        "avg_content_recall": avg_content_recall,
        "execution_success_rate": execution_success,
        "unsupported_claim_rate": unsupported_claim_rate,
        "category_breakdown": category_metrics,
        "per_case": results
    }
    
    return metrics


def save_evaluation_results(metrics: Dict[str, Any], output_path: Path = None):
    """Save evaluation results to JSON."""
    if output_path is None:
        output_path = Path("artifacts") / "agent_evaluation_results.json"
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)
    
    logger.info(f"Agent evaluation results saved to {output_path}")


def print_evaluation_summary(metrics: Dict[str, Any]):
    """Print evaluation summary."""
    print("\n" + "="*60)
    print("AGENT EVALUATION RESULTS")
    print("="*60)
    print(f"Total Test Cases:     {metrics['total_cases']}")
    print(f"Tool Selection Acc:   {metrics['tool_selection_accuracy']:.2%}")
    print(f"Avg Tool Precision:   {metrics['avg_tool_precision']:.2%}")
    print(f"Avg Tool Recall:      {metrics['avg_tool_recall']:.2%}")
    print(f"Avg Content Recall:   {metrics['avg_content_recall']:.2%}")
    print(f"Execution Success:    {metrics['execution_success_rate']:.2%}")
    print(f"Unsupported Claim %:  {metrics['unsupported_claim_rate']:.2%}")
    
    print("\nPer-Category:")
    for cat, m in metrics["category_breakdown"].items():
        print(f"  {cat:20s} ToolAcc: {m['tool_selection_accuracy']:.2%}  ContentRecall: {m['avg_content_recall']:.2%}")
    
    print("\nPer-Case:")
    for r in metrics["per_case"]:
        status = "✓" if r["tools_correct"] else "✗"
        print(f"  {status} {r['id']} ({r['category']}): {r['question'][:50]}...")
        print(f"      Tools: {r['tools_used']} | ContentRecall: {r['content_recall']:.2f} | Unsupported: {r['unsupported_claims']}")


def main():
    """Run agent evaluation."""
    logging.basicConfig(level=logging.INFO)
    
    try:
        metrics = evaluate_agent()
        print_evaluation_summary(metrics)
        save_evaluation_results(metrics)
        print(f"\n✅ Agent evaluation complete!")
    except Exception as e:
        print(f"❌ Evaluation failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()