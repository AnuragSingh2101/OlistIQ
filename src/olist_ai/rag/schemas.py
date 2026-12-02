"""
Pydantic Schemas for RAG Module
"""
from pydantic import BaseModel, Field
from typing import List, Optional
from enum import Enum


class DocumentSource(str, Enum):
    """Source document names."""
    DELIVERY_POLICY = "delivery_policy.md"
    SHIPPING_GUIDELINES = "shipping_guidelines.md"
    REFUND_POLICY = "refund_policy.md"
    SELLER_PERFORMANCE = "seller_performance.md"
    LOGISTICS_FAQ = "logistics_faq.md"


class Chunk(BaseModel):
    """A text chunk from a knowledge base document."""
    chunk_id: str = Field(..., description="Unique identifier for this chunk")
    document: DocumentSource = Field(..., description="Source document")
    section: str = Field(..., description="Section header (e.g., '## Standard Delivery SLA')")
    text: str = Field(..., description="Chunk text content")
    start_char: int = Field(..., description="Start character offset in document")
    end_char: int = Field(..., description="End character offset in document")
    
    # Metadata
    token_count: Optional[int] = None
    keywords: List[str] = Field(default_factory=list)


class RetrievalResult(BaseModel):
    """Result from RAG retrieval."""
    chunk: Chunk
    similarity_score: float = Field(..., ge=0.0, le=1.0, description="Cosine similarity score")
    rank: int = Field(..., ge=1, description="Rank in retrieval results (1 = best)")


class RetrievalRequest(BaseModel):
    """Request for RAG retrieval."""
    query: str = Field(..., min_length=1, max_length=1000, description="User query")
    top_k: int = Field(default=3, ge=1, le=10, description="Number of results to return")
    document_filter: Optional[List[DocumentSource]] = Field(
        default=None, description="Optional filter to specific documents"
    )


class RetrievalResponse(BaseModel):
    """Response from RAG retrieval."""
    query: str
    results: List[RetrievalResult]
    total_chunks_searched: int
    retrieval_time_ms: float


class IngestionStats(BaseModel):
    """Statistics from document ingestion."""
    documents_processed: int
    total_chunks: int
    total_characters: int
    avg_chunk_size: float
    documents: List[dict]