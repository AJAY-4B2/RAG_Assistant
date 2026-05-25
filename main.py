"""
GenAI RAG Assistant — FastAPI Entry Point
"""
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application startup: load knowledge base and build vector store.
    This runs once when the server starts.
    """
    from app.utils.loader import load_knowledge_base
    try:
        load_knowledge_base("docs.json")
        logger.info("✅ Knowledge base loaded and vector store is ready.")
    except Exception as e:
        logger.error(f"❌ Failed to load knowledge base: {e}")
        # Don't crash on startup; the /api/chat endpoint will return 503
    yield
    logger.info("Server shutting down.")


# Create FastAPI app
app = FastAPI(
    title="GenAI RAG Assistant",
    description="A production-grade chat assistant powered by RAG.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware (allow all origins for development)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files (frontend)
if os.path.exists("frontend"):
    app.mount("/static", StaticFiles(directory="frontend"), name="static")


# Register routes
from app.routes.chat import router as chat_router
app.include_router(chat_router)


# Serve frontend
@app.get("/")
def serve_frontend():
    if os.path.exists("frontend/index.html"):
        return FileResponse("frontend/index.html")
    return {"message": "RAG Assistant API is running. Use POST /api/chat"}


# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception(f"Unhandled exception: {exc}")
    return JSONResponse(status_code=500, content={"error": "Internal server error."})


if __name__ == "__main__":
    import uvicorn
    host = os.getenv("APP_HOST", "0.0.0.0")
    port = int(os.getenv("APP_PORT", 8000))
    uvicorn.run("main:app", host=host, port=port, reload=True)
