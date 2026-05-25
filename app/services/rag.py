"""
RAG Orchestrator: coordinates retrieval and prompt construction.
This is the core pipeline that ties all components together.
"""
import logging
from typing import Dict, Any

from app.services.embeddings import generate_embedding
from app.vectorstore.store import similarity_search
from app.prompts.templates import build_rag_prompt, build_fallback_response
from app.services.llm import call_llm
from app.services import session_manager

logger = logging.getLogger(__name__)

SIMILARITY_THRESHOLD = 0.3
TOP_K = 3


def process_query(session_id: str, user_message: str) -> Dict[str, Any]:
    """
    Full RAG pipeline:
    1. Get conversation history
    2. Generate query embedding
    3. Retrieve relevant chunks via similarity search
    4. Check threshold — fallback if no good match
    5. Build grounded prompt
    6. Call LLM
    7. Update session history
    8. Return response

    Returns dict with: reply, tokensUsed, retrievedChunks
    """
    # Step 1: Get conversation history
    history = session_manager.get_history(session_id)
    formatted_history = session_manager.format_history_for_prompt(history)
    logger.info(f"[RAG] session={session_id} | history_len={len(history)}")

    # Step 2: Generate query embedding
    logger.info(f"[RAG] Generating embedding for query: {user_message[:80]}")
    query_embedding = generate_embedding(user_message)

    # Step 3: Similarity search
    retrieved = similarity_search(
        query_embedding=query_embedding,
        top_k=TOP_K,
        threshold=SIMILARITY_THRESHOLD,
    )
    logger.info(f"[RAG] Retrieved {len(retrieved)} chunk(s) above threshold={SIMILARITY_THRESHOLD}")

    # Step 4: Check if retrieval found anything useful
    if not retrieved:
        logger.warning("[RAG] No relevant chunks found. Returning fallback response.")
        fallback = build_fallback_response()
        # Still record in history
        session_manager.add_message(session_id, "user", user_message)
        session_manager.add_message(session_id, "assistant", fallback)
        return {
            "reply": fallback,
            "tokensUsed": 0,
            "retrievedChunks": 0,
        }

    # Step 5: Build context from retrieved chunks
    context_parts = []
    for chunk in retrieved:
        context_parts.append(
            f"[Source: {chunk['title']} | Relevance: {chunk['score']:.2f}]\n{chunk['text']}"
        )
    retrieved_context = "\n\n---\n\n".join(context_parts)

    # Step 6: Build prompt
    prompt = build_rag_prompt(
        retrieved_context=retrieved_context,
        conversation_history=formatted_history,
        user_question=user_message,
    )
    logger.debug(f"[RAG] Prompt length: {len(prompt)} chars")

    # Step 7: Call LLM
    reply, tokens_used = call_llm(prompt)
    logger.info(f"[RAG] LLM response received. tokens_used={tokens_used}")

    # Step 8: Update session history
    session_manager.add_message(session_id, "user", user_message)
    session_manager.add_message(session_id, "assistant", reply)

    return {
        "reply": reply,
        "tokensUsed": tokens_used,
        "retrievedChunks": len(retrieved),
    }
