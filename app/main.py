"""
Main FastAPI application for AI Chatbot.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from app.config import settings
from app.database import db
from app.services.ai_service import ai_service
from app.models import HealthResponse
from app.routes.chat import router as chat_router
from app.routes.rag import router as rag_router
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for startup and shutdown events.
    """
    # Startup
    logger.info("Starting AI Chatbot service...")
    try:
        # Connect to MongoDB
        db.connect()
        # Load AI context data
        ai_service.load_context()
        logger.info("Startup complete - service is ready")
    except Exception as e:
        logger.error(f"Error during startup: {e}")
        raise

    yield

    # Shutdown
    logger.info("Shutting down...")
    db.disconnect()
    logger.info("Shutdown complete")


# Create FastAPI application
app = FastAPI(
    title="AI Chatbot API",
    description="RAG-enabled AI chatbot built with FastAPI, LangChain, ChromaDB, and Google Gemini",
    version="1.0.0",
    lifespan=lifespan,
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Health check endpoint
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint to verify service is running."""
    return HealthResponse(
        status="healthy", message="AI Chatbot service is running"
    )


# Include routers
app.include_router(chat_router)
app.include_router(rag_router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host=settings.host, port=settings.port, reload=True)
