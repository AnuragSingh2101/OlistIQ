"""
RAG Evaluation for OlistIQ AI

Evaluates retrieval quality using ground truth questions with expected sources.
"""
import json
import logging
from pathlib import Path
from typing import Dict, List, Any
import pandas as pd

from src.olist_ai.rag.retriever import retrieve, RetrievalResult
from src.olist_ai.rag.schemas import DocumentSource

logger = logging.getLogger(__name__)


# Ground truth evaluation questions
EVALUATION_QUESTIONS = [
    {
        "id": "rag_001",
        "question": "What is the standard delivery SLA for metropolitan areas?",
        "expected_document": DocumentSource.DELIVERY_POLICY,
        "expected_section": "Standard Delivery SLA",
        "keywords": ["metropolitan", "3-7", "business days", "SP", "RJ"]
    },
    {
        "id": "rag_002",
        "question": "How long does delivery take to remote northern regions like Roraima?",
        "expected_document": DocumentSource.DELIVERY_POLICY,
        "expected_section": "Standard Delivery SLA",
        "keywords": ["remote", "northern", "RR", "Roraima", "15-30", "business days"]
    },
    {
        "id": "rag_003",
        "question": "What compensation is provided for a delivery that is 5 days late?",
        "expected_document": DocumentSource.DELIVERY_POLICY,
        "expected_section": "Delay Compensation Policy",
        "keywords": ["4-7 days", "25%", "freight refund", "5%", "item value", "voucher"]
    },
    {
        "id": "rag_004",
        "question": "What is the freight calculation formula?",
        "expected_document": DocumentSource.SHIPPING_GUIDELINES,
        "expected_section": "Freight Calculation",
        "keywords": ["base rate", "weight surcharge", "volume surcharge", "handling fees"]
    },
    {
        "id": "rag_005",
        "question": "What are the weight surcharges for shipping?",
        "expected_document": DocumentSource.SHIPPING_GUIDELINES,
        "expected_section": "Weight Surcharges",
        "keywords": ["0.5-1kg", "R$ 3", "1-3kg", "R$ 8", "10-20kg", "R$ 40"]
    },
    {
        "id": "rag_006",
        "question": "How do I return a damaged item?",
        "expected_document": DocumentSource.REFUND_POLICY,
        "expected_section": "Refund Process",
        "keywords": ["48 hours", "photograph", "damaged", "return label", "seller responds"]
    },
    {
        "id": "rag_007",
        "question": "What is the refund timeline for credit card payments?",
        "expected_document": DocumentSource.REFUND_POLICY,
        "expected_section": "Refund Timelines",
        "keywords": ["credit card", "3-10", "business days", "bank dependent"]
    },
    {
        "id": "rag_008",
        "question": "What are the seller performance metrics and targets?",
        "expected_document": DocumentSource.SELLER_PERFORMANCE,
        "expected_section": "Core Metrics",
        "keywords": ["On-Time Shipping Rate", "95%", "Order Defect Rate", "1%", "Customer Response Time", "12 hours"]
    },
    {
        "id": "rag_009",
        "question": "What happens if a seller sells counterfeit items?",
        "expected_document": DocumentSource.SELLER_PERFORMANCE,
        "expected_section": "Critical Violations",
        "keywords": ["counterfeit", "permanent suspension", "immediate action"]
    },
    {
        "id": "rag_010",
        "question": "What is the delivery time for São Paulo state?",
        "expected_document": DocumentSource.LOGISTICS_FAQ,
        "expected_section": "Quick Reference",
        "keywords": ["SP", "São Paulo", "2-4", "Low"]
    },
    {
        "id": "rag_011",
        "question": "Can I change the delivery address after the order ships?",
        "expected_document": DocumentSource.LOGISTICS_FAQ,
        "expected_section": "General Shipping Questions",
        "keywords": ["after shipment", "No", "carrier intercept", "fees apply"]
    },
    {
        "id": "rag_012",
        "question": "What should I do if my package shows delivered but I didn't receive it?",
        "expected_document": DocumentSource.LOGISTICS_FAQ,
        "expected_section": "Delivery Issues",
        "keywords": ["delivered", "didn't receive", "check", "neighbors", "carrier", "24h", "Item Not Received"]
    },
    {
        "id": "rag_013",
        "question": "How is the estimated delivery date calculated?",
        "expected_document": DocumentSource.LOGISTICS_FAQ,
        "expected_section": "General Shipping Questions",
        "keywords": ["estimated delivery date", "seller location", "customer CEP", "distance tier", "cutoff time"]
    },
    {
        "id": "rag_014",
        "question": "Who pays for return shipping when the item is defective?",
        "expected_document": DocumentSource.LOGISTICS_FAQ,
        "expected_section": "Returns & Exchanges",
        "keywords": ["defective", "seller", "100%", "return freight"]
    },
    {
        "id": "rag_015",
        "question": "What is the free shipping threshold for most categories?",
        "expected_document": DocumentSource.LOGISTICS_FAQ,
        "expected_section": "Freight & Costs",
        "keywords": ["free shipping", "R$ 199", "order value"]
    },
    {
        "id": "rag_016",
        "question": "What are the packaging requirements for fragile items?",
        "expected_document": DocumentSource.SHIPPING_GUIDELINES,
        "expected_section": "Fragile Items",
        "keywords": ["5cm bubble wrap", "double boxing", "orientation arrows", "fragile stickers"]
    },
    {
        "id": "rag_017",
        "question": "What items are prohibited from shipping?",
        "expected_document": DocumentSource.SHIPPING_GUIDELINES,
        "expected_section": "Restricted & Prohibited Items",
        "keywords": ["prohibited", "weapons", "flammable", "illegal substances", "live animals", "perishable foods"]
    },
    {
        "id": "rag_018",
        "question": "What is the On-Time Shipping Rate target for Platinum sellers?",
        "expected_document": DocumentSource.SELLER_PERFORMANCE,
        "expected_section": "Core Metrics",
        "keywords": ["Platinum", "On-Time Shipping Rate", "95%", "30%"]
    },
    {
        "id": "rag_019",
        "question": "How long do I have to request a refund for an item not received?",
        "expected_document": DocumentSource.REFUND_POLICY,
        "expected_section": "Refund Eligibility",
        "keywords": ["not received", "30 days", "estimated delivery date"]
    },
    {
        "id": "rag_020",
        "question": "What is the dimensional weight factor for volume surcharge?",
        "expected_document": DocumentSource.SHIPPING_GUIDELINES,
        "expected_section": "Volume Surcharge",
        "keywords": ["dim factor", "6000", "cm³/kg", "L × W × H"]
    },
]


def evaluate_retrieval(top_k: int = 3) -> Dict[str, Any]:
    """
    Run RAG evaluation on ground truth questions.
    
    Args:
        top_k: Number of results to retrieve per query
        
    Returns:
        Evaluation metrics dictionary
    """
    results = []
    
    for q in EVALUATION_QUESTIONS:
        # Retrieve
        retrieved = retrieve(q["question"], top_k=top_k)
        
        # Check if expected document appears in results
        found_docs = [r.chunk.document for r in retrieved]
        expected_doc = q["expected_document"]
        doc_found = expected_doc in found_docs
        
        # Check rank of expected document
        doc_rank = None
        for i, r in enumerate(retrieved):
            if r.chunk.document == expected_doc:
                doc_rank = i + 1
                break
        
        # Check if expected section appears
        section_found = False
        if doc_rank:
            section_found = q["expected_section"].lower() in retrieved[doc_rank - 1].chunk.section.lower()
        
        # Keyword overlap
        retrieved_text = " ".join([r.chunk.text.lower() for r in retrieved])
        keyword_hits = sum(1 for kw in q["keywords"] if kw.lower() in retrieved_text)
        keyword_recall = keyword_hits / len(q["keywords"]) if q["keywords"] else 0
        
        result = {
            "id": q["id"],
            "question": q["question"],
            "expected_document": expected_doc.value,
            "expected_section": q["expected_section"],
            "doc_found": doc_found,
            "doc_rank": doc_rank,
            "section_found": section_found,
            "keyword_recall": keyword_recall,
            "retrieved_docs": [r.chunk.document.value for r in retrieved],
            "retrieved_sections": [r.chunk.section for r in retrieved],
            "similarity_scores": [r.similarity_score for r in retrieved],
        }
        results.append(result)
    
    # Aggregate metrics
    total = len(results)
    doc_found_count = sum(1 for r in results if r["doc_found"])
    section_found_count = sum(1 for r in results if r["section_found"])
    
    # Recall@k
    recall_at_k = doc_found_count / total
    
    # Mean Reciprocal Rank
    ranks = [r["doc_rank"] for r in results if r["doc_rank"]]
    mrr = sum(1.0 / r for r in ranks) / total if ranks else 0.0
    
    # Average keyword recall
    avg_keyword_recall = sum(r["keyword_recall"] for r in results) / total
    
    # Source attribution correctness (when doc found, is section correct?)
    source_correct = section_found_count / doc_found_count if doc_found_count > 0 else 0.0
    
    metrics = {
        "total_questions": total,
        "recall_at_k": recall_at_k,
        "mean_reciprocal_rank": mrr,
        "avg_keyword_recall": avg_keyword_recall,
        "source_attribution_correctness": source_correct,
        "document_found_rate": doc_found_count / total,
        "section_found_rate": section_found_count / total,
        "per_question": results
    }
    
    return metrics


def save_evaluation_results(metrics: Dict[str, Any], output_path: Path = None):
    """Save evaluation results to JSON."""
    if output_path is None:
        output_path = Path("artifacts") / "rag_evaluation_results.json"
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)
    
    logger.info(f"RAG evaluation results saved to {output_path}")


def print_evaluation_summary(metrics: Dict[str, Any]):
    """Print evaluation summary."""
    print("\n" + "="*60)
    print("RAG EVALUATION RESULTS")
    print("="*60)
    print(f"Total Questions:     {metrics['total_questions']}")
    print(f"Recall@{3}:          {metrics['recall_at_k']:.2%}")
    print(f"Mean Reciprocal Rank: {metrics['mean_reciprocal_rank']:.4f}")
    print(f"Avg Keyword Recall:  {metrics['avg_keyword_recall']:.2%}")
    print(f"Source Attribution:  {metrics['source_attribution_correctness']:.2%}")
    print(f"Doc Found Rate:      {metrics['document_found_rate']:.2%}")
    print(f"Section Found Rate:  {metrics['section_found_rate']:.2%}")
    
    print("\nPer-Question Details:")
    for r in metrics["per_question"]:
        status = "✓" if r["doc_found"] else "✗"
        rank = f" (rank {r['doc_rank']})" if r["doc_rank"] else ""
        print(f"  {status} {r['id']}: {r['question'][:60]}...{rank}")


def main():
    """Run RAG evaluation."""
    logging.basicConfig(level=logging.INFO)
    
    try:
        metrics = evaluate_retrieval(top_k=3)
        print_evaluation_summary(metrics)
        save_evaluation_results(metrics)
        print(f"\n✅ RAG evaluation complete!")
    except Exception as e:
        print(f"❌ Evaluation failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()