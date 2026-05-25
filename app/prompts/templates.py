"""
Prompt templates for the RAG assistant.
"""


def build_rag_prompt(
    retrieved_context: str,
    conversation_history: str,
    user_question: str,
) -> str:
    """
    Build the final prompt to send to the LLM.
    Combines retrieved context, conversation history, and the user question.
    """
    prompt = f"""You are a helpful, professional customer support assistant.

IMPORTANT INSTRUCTIONS:
- Answer ONLY using the provided context below.
- If the context does not contain enough information to answer the question, say: "I could not find enough information in the knowledge base to answer this question."
- Do not make up information or use outside knowledge.
- Be concise and clear.
- If relevant, mention where the user can find the feature (e.g., Settings > Security).

---

Context:
{retrieved_context}

---

Conversation History:
{conversation_history if conversation_history else "No previous conversation."}

---

User Question:
{user_question}

---

Answer:"""
    return prompt


def build_fallback_response() -> str:
    return (
        "I could not find enough information in the knowledge base to answer this question. "
        "Please try rephrasing your question or contact support for further assistance."
    )
