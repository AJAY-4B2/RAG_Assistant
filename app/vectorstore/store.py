"""
In-memory vector store for document embeddings.
Supports cosine similarity search with configurable threshold.
"""
import numpy as np
import logging
from typing import List, Dict, Any, Optional
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)

# Global in-memory vector store
_vector_store: List[Dict[str, Any]] = []


def add_document(chunk_id: str, title: str, text: str, embedding: List[float]):
    """Add a single document chunk with its embedding to the store."""
    _vector_store.append({
        "chunk_id": chunk_id,
        "title": title,
        "text": text,
        "embedding": np.array(embedding, dtype=np.float32),
    })


def build_store(chunks: List[Dict], embeddings: List[List[float]]):
    """
    Populate the vector store from a list of chunks and their embeddings.
    Clears any existing data first.
    """
    global _vector_store
    _vector_store = []

    for chunk, embedding in zip(chunks, embeddings):
        add_document(
            chunk_id=chunk["chunk_id"],
            title=chunk["title"],
            text=chunk["text"],
            embedding=embedding,
        )

    logger.info(f"Vector store built with {len(_vector_store)} chunks.")


def similarity_search(
    query_embedding: List[float],
    top_k: int = 3,
    threshold: float = 0.3,
) -> List[Dict[str, Any]]:
    """
    Search the vector store for the most similar chunks to a query embedding.

    Args:
        query_embedding: The embedding vector for the user query.
        top_k: Number of top results to return.
        threshold: Minimum cosine similarity score to include a result.

    Returns:
        List of matching chunks sorted by similarity score (descending).
    """
    if not _vector_store:
        logger.warning("Vector store is empty. No results returned.")
        return []

    query_vec = np.array(query_embedding, dtype=np.float32).reshape(1, -1)

    results = []
    for doc in _vector_store:
        doc_vec = doc["embedding"].reshape(1, -1)
        score = float(cosine_similarity(query_vec, doc_vec)[0][0])
        results.append({
            "chunk_id": doc["chunk_id"],
            "title": doc["title"],
            "text": doc["text"],
            "score": score,
        })

    # Sort by score descending
    results.sort(key=lambda x: x["score"], reverse=True)

    # Apply threshold filter
    results = [r for r in results if r["score"] >= threshold]

    # Log similarity scores for debugging
    for r in results[:top_k]:
        logger.info(f"[Retrieval] chunk_id={r['chunk_id']} title={r['title']} score={r['score']:.4f}")

    return results[:top_k]


def get_store_size() -> int:
    return len(_vector_store)
