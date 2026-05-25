"""
Chat API routes.
"""
import logging
from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.models.schemas import ChatRequest, ChatResponse, HealthResponse, ErrorResponse
from app.services.rag import process_query
from app.vectorstore.store import get_store_size

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


@router.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """
    Main chat endpoint. Runs the full RAG pipeline and returns the assistant reply.
    """
    if get_store_size() == 0:
        return JSONResponse(
            status_code=503,
            content={"error": "Knowledge base is not loaded. Server is still initializing."},
        )

    try:
        result = process_query(
            session_id=request.sessionId,
            user_message=request.message,
        )
        return ChatResponse(
            reply=result["reply"],
            tokensUsed=result["tokensUsed"],
            retrievedChunks=result["retrievedChunks"],
        )

    except ValueError as e:
        logger.error(f"Configuration error: {e}")
        return JSONResponse(status_code=400, content={"error": str(e)})

    except TimeoutError as e:
        logger.error(f"Timeout error: {e}")
        return JSONResponse(status_code=504, content={"error": "Request timeout. Please try again."})

    except RuntimeError as e:
        logger.error(f"Runtime error: {e}")
        return JSONResponse(status_code=502, content={"error": str(e)})

    except Exception as e:
        logger.exception(f"Unexpected error during chat: {e}")
        return JSONResponse(status_code=500, content={"error": "An unexpected error occurred."})
