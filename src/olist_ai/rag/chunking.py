"""
Document Chunking for RAG

Splits documents into overlapping chunks for retrieval.
Uses section-aware chunking with sliding window.
"""
import logging
from typing import List, Iterator, Tuple
from dataclasses import dataclass

from src.olist_ai.config import RAG_CONFIG
from src.olist_ai.rag.schemas import Chunk, DocumentSource
from src.olist_ai.rag.ingestion import Document, clean_text

logger = logging.getLogger(__name__)


@dataclass
class ChunkConfig:
    """Configuration for chunking."""
    chunk_size: int = RAG_CONFIG.CHUNK_SIZE
    chunk_overlap: int = RAG_CONFIG.CHUNK_OVERLAP
    min_chunk_size: int = 100  # Minimum viable chunk size


def sliding_window_chunks(
    text: str,
    chunk_size: int,
    overlap: int,
    min_size: int = 100
) -> Iterator[Tuple[str, int, int]]:
    """
    Generate overlapping chunks from text using sliding window.
    
    Args:
        text: Input text
        chunk_size: Target chunk size in characters
        overlap: Overlap between chunks in characters
        min_size: Minimum chunk size to yield
        
    Yields:
        Tuples of (chunk_text, start_char, end_char)
    """
    if len(text) <= chunk_size:
        yield text, 0, len(text)
        return
    
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        
        # Try to break at sentence boundary
        if end < len(text):
            # Look for sentence end within last 100 chars
            search_start = max(start, end - 100)
            sentence_end = text.rfind('. ', search_start, end)
            if sentence_end > start:
                end = sentence_end + 1  # Include the period
            else:
                # Look for any whitespace
                ws = text.rfind(' ', search_start, end)
                if ws > start:
                    end = ws
        
        chunk = text[start:end].strip()
        if len(chunk) >= min_size:
            yield chunk, start, end
        
        if end >= len(text):
            break
            
        start = end - overlap


def chunk_section(
    section_text: str,
    section_title: str,
    doc_source: DocumentSource,
    global_offset: int,
    config: ChunkConfig
) -> List[Chunk]:
    """
    Chunk a single section with sliding window.
    
    Args:
        section_text: Text content of the section
        section_title: Section header
        doc_source: Source document enum
        global_offset: Character offset in full document
        config: Chunking configuration
        
    Returns:
        List of Chunk objects
    """
    chunks = []
    cleaned = clean_text(section_text)
    
    if len(cleaned) < config.min_chunk_size:
        return chunks
    
    for i, (chunk_text, start, end) in enumerate(
        sliding_window_chunks(cleaned, config.chunk_size, config.chunk_overlap, config.min_chunk_size)
    ):
        chunk_id = f"{doc_source.value}::{section_title}::{i}"
        # Sanitize chunk_id
        chunk_id = chunk_id.replace(" ", "_").replace("/", "_").replace(".", "")
        
        chunks.append(Chunk(
            chunk_id=chunk_id,
            document=doc_source,
            section=section_title,
            text=chunk_text,
            start_char=global_offset + start,
            end_char=global_offset + end,
            token_count=len(chunk_text.split()),  # Rough estimate
        ))
    
    return chunks


def chunk_documents(documents: List[Document], config: ChunkConfig = None) -> List[Chunk]:
    """
    Chunk all documents into retrieval-ready pieces.
    
    Args:
        documents: List of loaded documents
        config: Chunking configuration (default: from RAG_CONFIG)
        
    Returns:
        List of all chunks across all documents
    """
    if config is None:
        config = ChunkConfig()
    
    all_chunks = []
    
    for doc in documents:
        for section_title, start_char, end_char in doc.sections:
            section_text = doc.content[start_char:end_char]
            
            # Include section title in chunk for context
            section_with_title = f"## {section_title}\n\n{section_text}"
            
            chunks = chunk_section(
                section_text=section_with_title,
                section_title=section_title,
                doc_source=doc.source,
                global_offset=start_char,
                config=config
            )
            all_chunks.extend(chunks)
    
    logger.info(f"Created {len(all_chunks)} chunks from {len(documents)} documents")
    return all_chunks


def get_chunk_stats(chunks: List[Chunk]) -> dict:
    """Get statistics about chunk distribution."""
    if not chunks:
        return {}
    
    sizes = [len(c.text) for c in chunks]
    by_doc = {}
    for c in chunks:
        by_doc[c.document.value] = by_doc.get(c.document.value, 0) + 1
    
    return {
        "total_chunks": len(chunks),
        "avg_size": sum(sizes) / len(sizes),
        "min_size": min(sizes),
        "max_size": max(sizes),
        "by_document": by_doc,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    from .ingestion import load_all_documents
    from src.olist_ai.config import PATHS
    
    docs = load_all_documents(PATHS.KNOWLEDGE_BASE)
    if docs:
        chunks = chunk_documents(docs)
        stats = get_chunk_stats(chunks)
        print(f"\n📦 Chunking Stats:")
        print(f"  Total chunks: {stats['total_chunks']}")
        print(f"  Avg size: {stats['avg_size']:.0f} chars")
        print(f"  Min/Max: {stats['min_size']}/{stats['max_size']}")
        print(f"  By document: {stats['by_document']}")
        
        # Show sample chunks
        print(f"\n📝 Sample chunks:")
        for c in chunks[:3]:
            print(f"  [{c.chunk_id}] {c.section[:50]}...")
            print(f"    Text: {c.text[:100]}...")
    else:
        print("No documents found. Check knowledge_base/ directory.")