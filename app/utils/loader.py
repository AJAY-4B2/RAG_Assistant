"""
Knowledge base loader utility.
Loads docs.json, chunks documents, generates embeddings, and builds vector store.
"""
import json
import logging
import os

from app.services.chunker import chunk_documents
from app.services.embeddings import generate_embeddings_batch
from app.vectorstore.store import build_store

logger = logging.getLogger(__name__)


def load_knowledge_base(docs_path: str = "docs.json"):
    """
    Full indexing pipeline:
    1. Load docs.json
    2. Chunk documents
    3. Generate embeddings for all chunks
    4. Build in-memory vector store
    """
    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"Knowledge base file not found: {docs_path}")

    logger.info(f"Loading knowledge base from: {docs_path}")
    with open(docs_path, "r", encoding="utf-8") as f:
        documents = json.load(f)

    logger.info(f"Loaded {len(documents)} documents.")

    # Chunk documents
    chunks = chunk_documents(documents)
    logger.info(f"Created {len(chunks)} chunks from {len(documents)} documents.")

    # Generate embeddings in batch
    texts = [chunk["text"] for chunk in chunks]
    logger.info("Generating embeddings for all chunks (this may take a moment)...")
    embeddings = generate_embeddings_batch(texts)
    logger.info(f"Generated {len(embeddings)} embeddings.")

    # Build vector store
    build_store(chunks, embeddings)
    logger.info("Vector store ready.")
