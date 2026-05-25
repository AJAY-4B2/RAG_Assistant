"""
Document chunking service.
Splits large documents into smaller chunks for better retrieval accuracy.
"""
from typing import List


def chunk_text(text: str, chunk_size: int = 400, overlap: int = 50) -> List[str]:
    """
    Split text into overlapping chunks of approximately chunk_size tokens.
    Uses word-boundary splitting to avoid cutting words in the middle.
    Overlap ensures context continuity between chunks.
    """
    words = text.split()
    if len(words) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end == len(words):
            break
        start = end - overlap  # overlap for context continuity

    return chunks


def chunk_documents(documents: List[dict]) -> List[dict]:
    """
    Load and chunk all documents from the knowledge base.
    Returns list of chunk dicts with metadata.
    """
    chunks = []
    for doc_idx, doc in enumerate(documents):
        title = doc.get("title", f"Document {doc_idx + 1}")
        content = doc.get("content", "")
        doc_chunks = chunk_text(content)

        for chunk_idx, chunk_text_content in enumerate(doc_chunks):
            chunks.append({
                "chunk_id": f"doc_{doc_idx}_chunk_{chunk_idx}",
                "title": title,
                "text": chunk_text_content,
            })

    return chunks
