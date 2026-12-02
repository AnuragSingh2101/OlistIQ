"""
Document Ingestion for RAG Knowledge Base

Loads, cleans, and prepares markdown documents for chunking and retrieval.
"""
import re
import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass

from src.olist_ai.config import PATHS, RAG_CONFIG
from src.olist_ai.rag.schemas import Chunk, DocumentSource, IngestionStats

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """Raw document with metadata."""
    source: DocumentSource
    content: str
    sections: List[Tuple[str, int, int]]  # (section_header, start_char, end_char)


def clean_text(text: str) -> str:
    """
    Clean markdown text for better retrieval.
    
    Args:
        text: Raw markdown text
        
    Returns:
        Cleaned text
    """
    # Remove markdown formatting but keep structure
    text = re.sub(r'#{1,6}\s*', '', text)  # Remove # headers but keep text
    text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)  # Bold
    text = re.sub(r'\*(.*?)\*', r'\1', text)  # Italic
    text = re.sub(r'`(.*?)`', r'\1', text)  # Inline code
    text = re.sub(r'```[\s\S]*?```', '', text)  # Code blocks
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)  # Links -> keep text
    text = re.sub(r'!\[([^\]]*)\]\([^)]+\)', '', text)  # Remove images
    text = re.sub(r'^\s*[-*+]\s+', '', text, flags=re.MULTILINE)  # List markers
    text = re.sub(r'^\s*\d+\.\s+', '', text, flags=re.MULTILINE)  # Numbered lists
    text = re.sub(r'\n{3,}', '\n\n', text)  # Collapse excessive newlines
    text = re.sub(r'[ \t]+', ' ', text)  # Collapse whitespace
    return text.strip()


def extract_sections(content: str) -> List[Tuple[str, int, int]]:
    """
    Extract section headers and their character positions.
    
    Args:
        content: Document content
        
    Returns:
        List of (section_title, start_char, end_char)
    """
    sections = []
    
    # Find all markdown headers (## and ###)
    header_pattern = re.compile(r'^(#{2,3})\s+(.+)$', re.MULTILINE)
    matches = list(header_pattern.finditer(content))
    
    for i, match in enumerate(matches):
        header_level = len(match.group(1))  # 2 or 3
        section_title = match.group(2).strip()
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
        sections.append((section_title, start, end))
    
    # If no headers found, treat entire document as one section
    if not sections:
        sections.append(("Full Document", 0, len(content)))
    
    return sections


def load_document(filepath: Path) -> Document:
    """
    Load a single markdown document.
    
    Args:
        filepath: Path to .md file
        
    Returns:
        Document object
    """
    content = filepath.read_text(encoding="utf-8")
    
    # Determine document source from filename
    source_map = {
        "delivery_policy.md": DocumentSource.DELIVERY_POLICY,
        "shipping_guidelines.md": DocumentSource.SHIPPING_GUIDELINES,
        "refund_policy.md": DocumentSource.REFUND_POLICY,
        "seller_performance.md": DocumentSource.SELLER_PERFORMANCE,
        "logistics_faq.md": DocumentSource.LOGISTICS_FAQ,
    }
    
    source = source_map.get(filepath.name, DocumentSource.DELIVERY_POLICY)
    sections = extract_sections(content)
    
    return Document(source=source, content=content, sections=sections)


def load_all_documents(kb_dir: Path = None) -> List[Document]:
    """
    Load all markdown documents from knowledge base directory.
    
    Args:
        kb_dir: Knowledge base directory (default: config path)
        
    Returns:
        List of Document objects
    """
    if kb_dir is None:
        kb_dir = PATHS.KNOWLEDGE_BASE
    
    if not kb_dir.exists():
        logger.warning(f"Knowledge base directory not found: {kb_dir}")
        return []
    
    documents = []
    for md_file in kb_dir.glob("*.md"):
        try:
            doc = load_document(md_file)
            documents.append(doc)
            logger.info(f"Loaded {md_file.name}: {len(doc.sections)} sections")
        except Exception as e:
            logger.error(f"Failed to load {md_file}: {e}")
    
    return documents


def ingest_documents(kb_dir: Path = None) -> IngestionStats:
    """
    Full ingestion pipeline: load, clean, chunk all documents.
    
    Args:
        kb_dir: Knowledge base directory
        
    Returns:
        IngestionStats with processing summary
    """
    from .chunking import chunk_documents
    
    documents = load_all_documents(kb_dir)
    
    if not documents:
        logger.warning("No documents found to ingest")
        return IngestionStats(
            documents_processed=0,
            total_chunks=0,
            total_characters=0,
            avg_chunk_size=0.0,
            documents=[]
        )
    
    # Chunk all documents
    all_chunks = chunk_documents(documents)
    
    # Compute stats
    total_chars = sum(len(c.text) for c in all_chunks)
    doc_stats = []
    
    for doc in documents:
        doc_chunks = [c for c in all_chunks if c.document == doc.source]
        doc_stats.append({
            "document": doc.source.value,
            "sections": len(doc.sections),
            "chunks": len(doc_chunks),
            "characters": sum(len(c.text) for c in doc_chunks),
        })
    
    stats = IngestionStats(
        documents_processed=len(documents),
        total_chunks=len(all_chunks),
        total_characters=total_chars,
        avg_chunk_size=total_chars / len(all_chunks) if all_chunks else 0,
        documents=doc_stats,
    )
    
    logger.info(f"Ingestion complete: {stats.documents_processed} docs, "
                f"{stats.total_chunks} chunks, {stats.total_characters} chars")
    
    return stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    stats = ingest_documents()
    print(f"\n📄 Ingestion Summary:")
    print(f"  Documents: {stats.documents_processed}")
    print(f"  Chunks: {stats.total_chunks}")
    print(f"  Total chars: {stats.total_characters:,}")
    print(f"  Avg chunk size: {stats.avg_chunk_size:.0f} chars")
    for doc in stats.documents:
        print(f"  - {doc['document']}: {doc['sections']} sections, {doc['chunks']} chunks")