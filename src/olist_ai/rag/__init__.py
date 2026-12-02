"""
RAG Module - Knowledge Base Retrieval
"""
from .schemas import Chunk, RetrievalResult
from .ingestion import ingest_documents
from .chunking import chunk_documents
from .retriever import Retriever, retrieve, get_retriever

__all__ = [
    "Chunk",
    "RetrievalResult",
    "ingest_documents",
    "chunk_documents",
    "Retriever",
    "retrieve",
    "get_retriever",
]