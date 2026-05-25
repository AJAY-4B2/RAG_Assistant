# GenAI RAG Assistant

A production-grade GenAI-powered Chat Assistant built with **FastAPI**, **Sentence Transformers**, and your choice of LLM (Claude, OpenAI, Gemini, or Mistral). Answers questions grounded in a custom document knowledge base using Retrieval-Augmented Generation (RAG).

---

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                          INDEXING PIPELINE (on startup)             │
│                                                                      │
│  docs.json ──► Chunker ──► Embedding Model ──► In-Memory            │
│                (400 tokens)  (all-MiniLM-L6-v2)  Vector Store       │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                          QUERY PIPELINE (per request)               │
│                                                                      │
│  User Question                                                       │
│       │                                                              │
│       ▼                                                              │
│  Generate Query Embedding  (same model as indexing)                  │
│       │                                                              │
│       ▼                                                              │
│  Cosine Similarity Search  (vs all stored vectors)                   │
│       │                                                              │
│       ▼                                                              │
│  Threshold Filter  (score < 0.3 → fallback)                         │
│       │                                                              │
│       ▼                                                              │
│  Top-3 Chunks Retrieved                                              │
│       │                                                              │
│       ▼                                                              │
│  Build RAG Prompt  [Context + History + Question]                    │
│       │                                                              │
│       ▼                                                              │
│  LLM API  (Claude / OpenAI / Gemini / Mistral)                       │
│       │                                                              │
│       ▼                                                              │
│  Grounded Response  → stored in session history                      │
└─────────────────────────────────────────────────────────────────────┘
```

---

## RAG Workflow Explanation

1. **Indexing** (runs once on startup):
   - Load `docs.json` containing 10 knowledge base documents
   - Chunk each document into ~400-word overlapping segments
   - Generate a numerical embedding vector for each chunk using `all-MiniLM-L6-v2`
   - Store all chunks + embeddings in an in-memory list

2. **Querying** (per user message):
   - Convert the user's question into an embedding using the same model
   - Compare against all stored embeddings using **cosine similarity**
   - Filter results below the similarity threshold (0.3)
   - Retrieve the top-3 most relevant chunks
   - Build a structured prompt with context + history + question
   - Send to LLM; return the grounded response

---

## Embedding Strategy

- **Model**: `sentence-transformers/all-MiniLM-L6-v2` (local, no API key needed)
- **Dimensions**: 384
- **Batch embedding** at startup for efficiency
- **Chunk size**: ~400 words with 50-word overlap for context continuity
- Optional: set `EMBEDDING_PROVIDER=openai` to use `text-embedding-3-small` instead

---

## Similarity Search Logic

```python
from sklearn.metrics.pairwise import cosine_similarity

score = cosine_similarity([query_vector], [doc_vector])[0][0]
```

- **Metric**: Cosine Similarity — measures the angle between vectors, not magnitude
- **Score range**: 0 (not similar) → 1 (identical)
- **Threshold**: 0.3 — below this, a fallback message is returned instead of guessing
- **Top-K**: 3 chunks are retrieved and combined into the context window

---

## Prompt Design Reasoning

```
You are a helpful assistant.
Use ONLY the provided context to answer.

Context:
[Source: Title | Relevance: 0.87]
<chunk text>

---

[Source: Title | Relevance: 0.76]
<chunk text>

Conversation History:
User: ...
Assistant: ...

Question:
<user question>

Answer:
```

- **Grounding**: Model is instructed to use *only* the context — prevents hallucination
- **Low temperature (0.2)**: More deterministic, factual outputs
- **Source attribution**: Each chunk shows its document title and similarity score
- **History**: Last 5 user-assistant pairs are included for follow-up question support

---

## Setup Instructions

### 1. Clone the repository
```bash
git clone https://github.com/<username>/rag-assistant
cd rag-assistant
```

### 2. Create virtual environment
```bash
python -m venv venv
source venv/bin/activate       # Linux/Mac
venv\Scripts\activate          # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure environment
```bash
cp .env.example .env
```

Edit `.env`:
```
LLM_PROVIDER=claude          # or openai, gemini, mistral
LLM_API_KEY=your_api_key_here
EMBEDDING_PROVIDER=local      # local uses sentence-transformers (no key needed)
```

### 5. Run the server
```bash
python main.py
```

Open http://localhost:8000 in your browser.

---

## API Reference

### POST /api/chat
```json
Request:
{
  "sessionId": "sess_abc123",
  "message": "How do I reset my password?"
}

Response:
{
  "reply": "You can reset your password from Settings > Security > Change Password...",
  "tokensUsed": 312,
  "retrievedChunks": 3
}
```

### GET /health
```json
{ "status": "healthy" }
```

---

## Project Structure

```
rag-assistant/
├── main.py                     # FastAPI entry point
├── docs.json                   # Knowledge base (10 documents)
├── requirements.txt
├── .env.example
├── README.md
│
├── app/
│   ├── routes/
│   │   └── chat.py             # /api/chat and /health endpoints
│   ├── services/
│   │   ├── rag.py              # RAG orchestrator (core pipeline)
│   │   ├── embeddings.py       # Embedding generation
│   │   ├── chunker.py          # Document chunking
│   │   ├── llm.py              # LLM provider integrations
│   │   └── session_manager.py  # Conversation history
│   ├── vectorstore/
│   │   └── store.py            # In-memory vector store + cosine search
│   ├── prompts/
│   │   └── templates.py        # Prompt construction
│   ├── models/
│   │   └── schemas.py          # Pydantic request/response models
│   └── utils/
│       └── loader.py           # Knowledge base loader
│
└── frontend/
    ├── index.html              # Chat UI
    ├── styles.css              # Dark editorial theme
    └── app.js                  # Frontend interaction logic
```

---

## Evaluation Checklist

| Requirement | Status |
|---|---|
| RAG Architecture (embed → retrieve → prompt → LLM) | ✅ |
| Cosine similarity search | ✅ |
| Similarity threshold + fallback | ✅ |
| LLM integration (Claude/OpenAI/Gemini/Mistral) | ✅ |
| Prompt with context + history + question | ✅ |
| Session-based conversation history (last 5 pairs) | ✅ |
| POST /api/chat endpoint | ✅ |
| GET /health endpoint | ✅ |
| Request validation + structured errors | ✅ |
| HTML frontend with send, loading, session | ✅ |
| docs.json with 10 meaningful documents | ✅ |
| Token usage logging | ✅ |
| Error handling (auth, rate limit, timeout) | ✅ |
