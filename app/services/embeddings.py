"""
Embedding generation service.
Supports local sentence-transformers (default) and OpenAI embeddings.
"""
import os
import logging
from typing import List

logger = logging.getLogger(__name__)

_model = None


def _get_local_model():
    """Lazy-load the sentence-transformers model."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        logger.info("Loading sentence-transformers model: all-MiniLM-L6-v2")
        _model = SentenceTransformer("all-MiniLM-L6-v2")
        logger.info("Embedding model loaded successfully.")
    return _model


def generate_embedding(text: str) -> List[float]:
    """
    Generate an embedding vector for a given text string.
    Uses local sentence-transformers by default.
    Falls back to OpenAI if EMBEDDING_PROVIDER=openai.
    """
    provider = os.getenv("EMBEDDING_PROVIDER", "local").lower()

    if provider == "openai":
        return _openai_embedding(text)
    else:
        return _local_embedding(text)


def generate_embeddings_batch(texts: List[str]) -> List[List[float]]:
    """
    Batch generate embeddings for multiple texts (more efficient).
    """
    provider = os.getenv("EMBEDDING_PROVIDER", "local").lower()

    if provider == "openai":
        return [_openai_embedding(t) for t in texts]
    else:
        model = _get_local_model()
        embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        return embeddings.tolist()


def _local_embedding(text: str) -> List[float]:
    model = _get_local_model()
    embedding = model.encode([text], show_progress_bar=False, convert_to_numpy=True)
    return embedding[0].tolist()


def _openai_embedding(text: str) -> List[float]:
    import openai
    api_key = os.getenv("EMBEDDING_API_KEY") or os.getenv("LLM_API_KEY")
    client = openai.OpenAI(api_key=api_key)
    response = client.embeddings.create(
        input=text,
        model="text-embedding-3-small"
    )
    return response.data[0].embedding
