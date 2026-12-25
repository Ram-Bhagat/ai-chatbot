"""
Chat API routes for the AI chatbot.
Enhanced with RAG pipeline for context-aware responses.
"""

from fastapi import APIRouter, HTTPException
from app.models import ChatRequest, ChatResponse
from app.services.ai_service import ai_service
from rag_pipeline import rag_pipeline
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Handle chat messages with RAG-enhanced AI responses.

    This endpoint now uses the RAG pipeline to:
    1. Search your ChromaDB knowledge base for relevant context
    2. Generate responses grounded in your actual company data
    3. Provide accurate, company-specific answers

    Falls back to basic AI if no relevant context is found.

    Args:
        request: ChatRequest containing user message

    Returns:
        ChatResponse with context-aware AI response
    """
    try:
        logger.info(f"Received chat request: {request.message[:50]}...")

        # Try RAG-enhanced response first
        try:
            rag_result = rag_pipeline.query(
                question=request.message,
                top_k=4,
                include_sources=False,  # Set to True if you want source info in response
            )

            # Use RAG answer if context was found
            if rag_result.get("context_found", False):
                logger.info("Using RAG-enhanced response with company knowledge")
                ai_response = rag_result["answer"]
            else:
                # Fallback to basic AI if no relevant context
                logger.info("No relevant context found, using basic AI response")
                ai_response = ai_service.generate_response(request.message)

        except Exception as rag_error:
            # Fallback to basic AI if RAG fails
            logger.warning(f"RAG pipeline error, falling back to basic AI: {rag_error}")
            ai_response = ai_service.generate_response(request.message)

        return ChatResponse(
            response=ai_response, conversation_id=request.conversation_id
        )

    except Exception as e:
        logger.error(f"Error in chat endpoint: {e}")
        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing your message. Please try again.",
        )
