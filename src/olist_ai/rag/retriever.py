"""
TF-IDF + Cosine Similarity Retriever for RAG

Implements document retrieval using scikit-learn's TF-IDF vectorizer.
"""
import logging
import pickle
from pathlib import Path
from typing import List, Optional, Dict, Any
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.olist_ai.config import PATHS, RAG_CONFIG
from src.olist_ai.rag.schemas import (
    Chunk, RetrievalResult, RetrievalRequest, RetrievalResponse,
    DocumentSource
)
from src.olist_ai.rag.ingestion import load_all_documents
from src.olist_ai.rag.chunking import chunk_documents

logger = logging.getLogger(__name__)

# Global retriever instance
_retriever_instance = None


class Retriever:
    """TF-IDF based document retriever."""
    
    def __init__(
        self,
        chunks: List[Chunk] = None,
        vectorizer: TfidfVectorizer = None,
        tfidf_matrix: np.ndarray = None,
        config: Dict[str, Any] = None
    ):
        self.chunks = chunks or []
        self.vectorizer = vectorizer
        self.tfidf_matrix = tfidf_matrix
        self.config = config or {
            "max_features": RAG_CONFIG.TFIDF_MAX_FEATURES,
            "ngram_range": RAG_CONFIG.TFIDF_NGRAM_RANGE,
            "top_k": RAG_CONFIG.TOP_K,
        }
        self._is_fitted = vectorizer is not None and tfidf_matrix is not None
    
    def fit(self, chunks: List[Chunk]) -> "Retriever":
        """
        Fit the TF-IDF vectorizer on chunks.
        
        Args:
            chunks: List of Chunk objects
            
        Returns:
            Self for chaining
        """
        self.chunks = chunks
        texts = [c.text for c in chunks]
        
        self.vectorizer = TfidfVectorizer(
            max_features=self.config["max_features"],
            ngram_range=self.config["ngram_range"],
            stop_words=None,  # Keep Portuguese stop words for domain terms
            lowercase=True,
            strip_accents="unicode",
            min_df=1,
            max_df=0.95,
        )
        
        logger.info(f"Fitting TF-IDF on {len(texts)} chunks...")
        self.tfidf_matrix = self.vectorizer.fit_transform(texts)
        self._is_fitted = True
        
        logger.info(f"TF-IDF matrix shape: {self.tfidf_matrix.shape}")
        return self
    
    def retrieve(
        self,
        query: str,
        top_k: int = None,
        document_filter: List[DocumentSource] = None
    ) -> List[RetrievalResult]:
        """
        Retrieve top-k most similar chunks for a query.
        
        Args:
            query: Search query
            top_k: Number of results (default: config top_k)
            document_filter: Optional filter by document source
            
        Returns:
            List of RetrievalResult sorted by similarity (highest first)
        """
        if not self._is_fitted:
            raise ValueError("Retriever not fitted. Call fit() first or load from disk.")
        
        if top_k is None:
            top_k = self.config["top_k"]
        
        # Vectorize query
        query_vec = self.vectorizer.transform([query])
        
        # Compute cosine similarity
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        
        # Get top-k indices
        top_indices = np.argsort(similarities)[::-1][:top_k * 3]  # Get more for filtering
        
        # Filter by document if specified
        if document_filter:
            filtered_indices = [
                i for i in top_indices 
                if self.chunks[i].document in document_filter
            ]
            top_indices = filtered_indices[:top_k]
        else:
            top_indices = top_indices[:top_k]
        
        # Build results
        results = []
        for rank, idx in enumerate(top_indices, 1):
            if similarities[idx] > 0:  # Only return non-zero similarity
                results.append(RetrievalResult(
                    chunk=self.chunks[idx],
                    similarity_score=float(similarities[idx]),
                    rank=rank
                ))
        
        return results
    
    def save(self, path: Path = None) -> Path:
        """
        Save retriever to disk.
        
        Args:
            path: Directory to save to (default: artifacts/retriever)
            
        Returns:
            Path to saved directory
        """
        if path is None:
            path = PATHS.ARTIFACTS / "retriever"
        
        path.mkdir(parents=True, exist_ok=True)
        
        # Save chunks
        chunks_data = [
            {
                "chunk_id": c.chunk_id,
                "document": c.document.value,
                "section": c.section,
                "text": c.text,
                "start_char": c.start_char,
                "end_char": c.end_char,
                "token_count": c.token_count,
                "keywords": c.keywords,
            }
            for c in self.chunks
        ]
        
        import json
        with open(path / "chunks.json", "w", encoding="utf-8") as f:
            json.dump(chunks_data, f, ensure_ascii=False, indent=2)
        
        # Save vectorizer and matrix
        with open(path / "vectorizer.pkl", "wb") as f:
            pickle.dump(self.vectorizer, f)
        
        with open(path / "tfidf_matrix.pkl", "wb") as f:
            pickle.dump(self.tfidf_matrix, f)
        
        # Save config
        with open(path / "config.json", "w") as f:
            json.dump(self.config, f, indent=2)
        
        logger.info(f"Saved retriever to {path}")
        return path
    
    @classmethod
    def load(cls, path: Path = None) -> "Retriever":
        """
        Load retriever from disk.
        
        Args:
            path: Directory to load from (default: artifacts/retriever)
            
        Returns:
            Fitted Retriever instance
        """
        if path is None:
            path = PATHS.ARTIFACTS / "retriever"
        
        import json
        
        # Load chunks
        with open(path / "chunks.json", "r", encoding="utf-8") as f:
            chunks_data = json.load(f)
        
        chunks = [
            Chunk(
                chunk_id=d["chunk_id"],
                document=DocumentSource(d["document"]),
                section=d["section"],
                text=d["text"],
                start_char=d["start_char"],
                end_char=d["end_char"],
                token_count=d.get("token_count"),
                keywords=d.get("keywords", []),
            )
            for d in chunks_data
        ]
        
        # Load vectorizer and matrix
        with open(path / "vectorizer.pkl", "rb") as f:
            vectorizer = pickle.load(f)
        
        with open(path / "tfidf_matrix.pkl", "rb") as f:
            tfidf_matrix = pickle.load(f)
        
        # Load config
        with open(path / "config.json", "r") as f:
            config = json.load(f)
        
        retriever = cls(chunks=chunks, vectorizer=vectorizer, tfidf_matrix=tfidf_matrix, config=config)
        logger.info(f"Loaded retriever from {path}: {len(chunks)} chunks")
        return retriever


def build_retriever(kb_dir: Path = None, save: bool = True) -> Retriever:
    """
    Build retriever from knowledge base documents.
    
    Args:
        kb_dir: Knowledge base directory
        save: Whether to save to disk
        
    Returns:
        Fitted Retriever instance
    """
    # Load and chunk documents
    documents = load_all_documents(kb_dir)
    if not documents:
        raise ValueError(f"No documents found in {kb_dir or PATHS.KNOWLEDGE_BASE}")
    
    chunks = chunk_documents(documents)
    if not chunks:
        raise ValueError("No chunks generated from documents")
    
    # Create and fit retriever
    retriever = Retriever().fit(chunks)
    
    if save:
        retriever.save()
    
    return retriever


def get_retriever() -> Retriever:
    """Get global retriever instance (build or load)."""
    global _retriever_instance
    
    if _retriever_instance is not None:
        return _retriever_instance
    
    # Try to load from disk
    retriever_path = PATHS.ARTIFACTS / "retriever"
    if (retriever_path / "chunks.json").exists():
        try:
            _retriever_instance = Retriever.load()
            return _retriever_instance
        except Exception as e:
            logger.warning(f"Failed to load retriever: {e}. Building new one.")
    
    # Build new
    _retriever_instance = build_retriever()
    return _retriever_instance


def retrieve(
    query: str,
    top_k: int = 3,
    document_filter: List[DocumentSource] = None
) -> List[RetrievalResult]:
    """
    Convenience function for retrieval.
    
    Args:
        query: Search query
        top_k: Number of results
        document_filter: Optional document filter
        
    Returns:
        List of RetrievalResult
    """
    retriever = get_retriever()
    return retriever.retrieve(query, top_k, document_filter)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Build and test
    try:
        retriever = build_retriever()
        
        # Test queries
        test_queries = [
            "What is the delivery policy for remote areas?",
            "How do I return a damaged item?",
            "What are the seller performance metrics?",
            "Freight calculation for North region",
            "Refund timeline for credit card",
        ]
        
        for query in test_queries:
            print(f"\n🔍 Query: {query}")
            results = retriever.retrieve(query, top_k=3)
            for r in results:
                print(f"  [{r.rank}] {r.chunk.document.value} :: {r.chunk.section[:50]}")
                print(f"      Score: {r.similarity_score:.4f}")
                print(f"      Text: {r.chunk.text[:150]}...")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()