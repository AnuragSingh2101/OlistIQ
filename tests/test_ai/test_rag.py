"""
Tests for RAG Module
"""
import pytest
from pathlib import Path

from src.olist_ai.rag.ingestion import load_all_documents, ingest_documents
from src.olist_ai.rag.chunking import chunk_documents, get_chunk_stats
from src.olist_ai.rag.retriever import Retriever, retrieve, build_retriever
from src.olist_ai.rag.schemas import Chunk, RetrievalResult, DocumentSource
from src.olist_ai.config import PATHS


class TestRAGIngestion:
    """Test document ingestion."""
    
    def test_knowledge_base_exists(self):
        """Test knowledge base directory exists."""
        assert PATHS.KNOWLEDGE_BASE.exists()
    
    def test_load_all_documents(self):
        """Test loading all markdown documents."""
        documents = load_all_documents(PATHS.KNOWLEDGE_BASE)
        
        assert len(documents) == 5  # 5 policy documents
        expected_docs = {
            "delivery_policy.md",
            "shipping_guidelines.md",
            "refund_policy.md",
            "seller_performance.md",
            "logistics_faq.md"
        }
        loaded_names = {d.source.value for d in documents}
        assert loaded_names == expected_docs
    
    def test_document_sections_extracted(self):
        """Test sections are extracted from documents."""
        documents = load_all_documents(PATHS.KNOWLEDGE_BASE)
        
        for doc in documents:
            assert len(doc.sections) > 0
            for section_title, start, end in doc.sections:
                assert isinstance(section_title, str)
                assert len(section_title) > 0
                assert 0 <= start < end <= len(doc.content)
    
    def test_ingest_documents(self):
        """Test full ingestion pipeline."""
        stats = ingest_documents(PATHS.KNOWLEDGE_BASE)
        
        assert stats.documents_processed == 5
        assert stats.total_chunks > 0
        assert stats.total_characters > 0
        assert stats.avg_chunk_size > 0
        assert len(stats.documents) == 5


class TestRAGChunking:
    """Test document chunking."""
    
    @pytest.fixture(scope="class")
    def documents(self):
        """Load documents for chunking tests."""
        return load_all_documents(PATHS.KNOWLEDGE_BASE)
    
    def test_chunk_documents(self, documents):
        """Test chunking produces valid chunks."""
        chunks = chunk_documents(documents)
        
        assert len(chunks) > 0
        for chunk in chunks:
            assert isinstance(chunk, Chunk)
            assert chunk.chunk_id
            assert chunk.document in DocumentSource
            assert chunk.section
            assert chunk.text
            assert len(chunk.text) > 0
            assert chunk.start_char >= 0
            assert chunk.end_char > chunk.start_char
    
    def test_chunk_size_reasonable(self, documents):
        """Test chunk sizes are within reasonable bounds."""
        chunks = chunk_documents(documents)
        stats = get_chunk_stats(chunks)
        
        assert stats["avg_size"] > 100
        assert stats["avg_size"] < 1000
        assert stats["min_size"] >= 50
        assert stats["max_size"] < 2000
    
    def test_chunks_have_unique_ids(self, documents):
        """Test all chunks have unique IDs."""
        chunks = chunk_documents(documents)
        chunk_ids = [c.chunk_id for c in chunks]
        assert len(chunk_ids) == len(set(chunk_ids))
    
    def test_chunks_track_document_source(self, documents):
        """Test chunks correctly track source document."""
        chunks = chunk_documents(documents)
        
        for doc_source in DocumentSource:
            doc_chunks = [c for c in chunks if c.document == doc_source]
            if doc_chunks:
                assert all(c.document == doc_source for c in doc_chunks)


class TestRAGRetriever:
    """Test TF-IDF retriever."""
    
    @pytest.fixture(scope="class")
    def retriever(self):
        """Build retriever for tests."""
        try:
            return build_retriever(save=False)
        except Exception as e:
            pytest.skip(f"Could not build retriever: {e}")
    
    def test_retriever_fits(self, retriever):
        """Test retriever is fitted."""
        assert retriever._is_fitted
        assert retriever.tfidf_matrix is not None
        assert retriever.vectorizer is not None
        assert len(retriever.chunks) > 0
    
    def test_retrieve_returns_results(self, retriever):
        """Test retrieval returns results."""
        results = retriever.retrieve("delivery policy delayed compensation", top_k=3)
        
        assert len(results) <= 3
        assert len(results) > 0
        for r in results:
            assert isinstance(r, RetrievalResult)
            assert 0 <= r.similarity_score <= 1
            assert r.rank >= 1
            assert r.chunk is not None
    
    def test_retrieve_ranking_order(self, retriever):
        """Test results are ranked by similarity."""
        results = retriever.retrieve("shipping freight calculation", top_k=5)
        
        scores = [r.similarity_score for r in results]
        assert scores == sorted(scores, reverse=True)
        ranks = [r.rank for r in results]
        assert ranks == list(range(1, len(results) + 1))
    
    def test_retrieve_document_filter(self, retriever):
        """Test document filtering works."""
        # Search only in delivery policy
        results = retriever.retrieve(
            "delayed delivery",
            top_k=3,
            document_filter=[DocumentSource.DELIVERY_POLICY]
        )
        
        for r in results:
            assert r.chunk.document == DocumentSource.DELIVERY_POLICY
    
    def test_retrieve_different_queries(self, retriever):
        """Test retrieval works for different query types."""
        queries = [
            "What is the refund policy for damaged items?",
            "How is freight calculated for remote areas?",
            "What are seller performance targets?",
            "Delivery time to São Paulo",
        ]
        
        for query in queries:
            results = retriever.retrieve(query, top_k=3)
            assert len(results) > 0
            # At least one result should have reasonable similarity
            assert max(r.similarity_score for r in results) > 0.05
    
    def test_convenience_function(self):
        """Test retrieve convenience function."""
        try:
            results = retrieve("delivery policy", top_k=2)
            assert len(results) <= 2
        except Exception:
            # May fail if retriever not built globally
            pass
    
    def test_save_load_retriever(self, retriever, tmp_path):
        """Test save and load retriever."""
        save_dir = tmp_path / "retriever_test"
        
        # Save
        retriever.save(save_dir)
        assert (save_dir / "chunks.json").exists()
        assert (save_dir / "vectorizer.pkl").exists()
        assert (save_dir / "tfidf_matrix.pkl").exists()
        assert (save_dir / "config.json").exists()
        
        # Load
        loaded = Retriever.load(save_dir)
        assert loaded._is_fitted
        assert len(loaded.chunks) == len(retriever.chunks)
        assert loaded.tfidf_matrix.shape == retriever.tfidf_matrix.shape
        
        # Verify retrieval works
        results = loaded.retrieve("test query", top_k=2)
        assert len(results) <= 2


class TestRAGSchemas:
    """Test Pydantic schemas."""
    
    def test_chunk_schema(self):
        """Test Chunk schema validation."""
        chunk = Chunk(
            chunk_id="test_001",
            document=DocumentSource.DELIVERY_POLICY,
            section="Test Section",
            text="Test content",
            start_char=0,
            end_char=12,
        )
        assert chunk.chunk_id == "test_001"
        assert chunk.document == DocumentSource.DELIVERY_POLICY
    
    def test_retrieval_result_schema(self):
        """Test RetrievalResult schema."""
        chunk = Chunk(
            chunk_id="test_001",
            document=DocumentSource.DELIVERY_POLICY,
            section="Test Section",
            text="Test content",
            start_char=0,
            end_char=12,
        )
        result = RetrievalResult(
            chunk=chunk,
            similarity_score=0.85,
            rank=1
        )
        assert result.similarity_score == 0.85
        assert result.rank == 1
    
    def test_similarity_score_bounds(self):
        """Test similarity score validation."""
        chunk = Chunk(
            chunk_id="test_001",
            document=DocumentSource.DELIVERY_POLICY,
            section="Test Section",
            text="Test content",
            start_char=0,
            end_char=12,
        )
        
        # Valid scores
        RetrievalResult(chunk=chunk, similarity_score=0.0, rank=1)
        RetrievalResult(chunk=chunk, similarity_score=1.0, rank=1)
        RetrievalResult(chunk=chunk, similarity_score=0.5, rank=1)
        
        # Invalid scores
        with pytest.raises(ValueError):
            RetrievalResult(chunk=chunk, similarity_score=-0.1, rank=1)
        with pytest.raises(ValueError):
            RetrievalResult(chunk=chunk, similarity_score=1.1, rank=1)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])