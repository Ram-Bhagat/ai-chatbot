"""
RAG API Routes
Endpoints for querying the RAG pipeline using existing ChromaDB collection
"""

from fastapi import APIRouter, HTTPException, Form
from pydantic import BaseModel
from typing import List, Optional, Dict
import logging
from rag_pipeline import rag_pipeline

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/rag", tags=["RAG"])


# Pydantic Models
class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = None
    include_sources: bool = True


class QueryResponse(BaseModel):
    answer: str
    context_found: bool
    sources: Optional[List[Dict]] = None


class SearchRequest(BaseModel):
    query: str
    top_k: Optional[int] = None


class AddDocumentsRequest(BaseModel):
    documents: List[str]
    metadatas: Optional[List[Dict]] = None
    ids: Optional[List[str]] = None


class ChatRequest(BaseModel):
    question: str
    chat_history: Optional[List[Dict]] = None
    top_k: Optional[int] = None


class StatusResponse(BaseModel):
    status: str
    message: Optional[str] = None
    data: Optional[Dict] = None


@router.post("/query", response_model=QueryResponse)
async def query_rag(request: QueryRequest):
    """
    Query the RAG system with a question

    This endpoint:
    1. Generates embedding for the question
    2. Retrieves relevant documents from ChromaDB
    3. Sends context + question to LLM
    4. Returns generated answer with sources

    Args:
        request: Query request with question and options

    Returns:
        Answer and optionally source documents
    """
    try:
        logger.info(f"Received query: {request.question[:100]}...")

        result = rag_pipeline.query(
            question=request.question,
            top_k=request.top_k,
            include_sources=request.include_sources,
        )

        return QueryResponse(
            answer=result["answer"],
            context_found=result.get("context_found", True),
            sources=result.get("sources"),
        )

    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/search")
async def search_documents(request: SearchRequest):
    """
    Perform similarity search without LLM generation

    This endpoint:
    1. Generates embedding for the query
    2. Retrieves similar documents from ChromaDB
    3. Returns documents with similarity scores

    Args:
        request: Search request with query

    Returns:
        List of similar documents with scores
    """
    try:
        logger.info(f"Received search query: {request.query[:100]}...")

        results = rag_pipeline.search_only(query=request.query, top_k=request.top_k)

        return results

    except Exception as e:
        logger.error(f"Error performing search: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/chat", response_model=QueryResponse)
async def chat_with_history(request: ChatRequest):
    """
    Chat with conversation history context

    Args:
        request: Chat request with question and history

    Returns:
        Response considering chat history
    """
    try:
        logger.info(f"Received chat message: {request.question[:100]}...")

        result = rag_pipeline.chat_with_context(
            question=request.question,
            chat_history=request.chat_history,
            top_k=request.top_k,
        )

        return QueryResponse(
            answer=result["answer"], context_found=True, sources=result.get("sources")
        )

    except Exception as e:
        logger.error(f"Error in chat: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/add-documents", response_model=StatusResponse)
async def add_documents(request: AddDocumentsRequest):
    """
    Add new documents to the ChromaDB collection

    Args:
        request: Request with documents to add

    Returns:
        Status response
    """
    try:
        logger.info(f"Adding {len(request.documents)} documents...")

        result = rag_pipeline.add_documents(
            documents=request.documents, metadatas=request.metadatas, ids=request.ids
        )

        return StatusResponse(
            status="success",
            message=f"Added {result['added_count']} documents",
            data=result,
        )

    except Exception as e:
        logger.error(f"Error adding documents: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/stats", response_model=StatusResponse)
async def get_collection_stats():
    """
    Get statistics about the ChromaDB collection

    Returns:
        Collection statistics
    """
    try:
        stats = rag_pipeline.get_collection_stats()

        return StatusResponse(status="success", data=stats)

    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/peek")
async def peek_documents(limit: int = 5):
    """
    Peek at sample documents in the collection

    Args:
        limit: Number of documents to peek

    Returns:
        Sample documents
    """
    try:
        result = rag_pipeline.peek_documents(limit=limit)
        return result

    except Exception as e:
        logger.error(f"Error peeking documents: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/health", response_model=StatusResponse)
async def health_check():
    """
    Check health of RAG pipeline components

    Returns:
        Health status of all components
    """
    try:
        health = rag_pipeline.health_check()

        return StatusResponse(status=health["status"], data=health)

    except Exception as e:
        logger.error(f"Error in health check: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Simple form-based endpoints for testing
@router.post("/query-simple")
async def query_simple(
    question: str = Form(...), top_k: int = Form(4), include_sources: bool = Form(True)
):
    """
    Simple form-based query endpoint for testing
    """
    try:
        result = rag_pipeline.query(
            question=question, top_k=top_k, include_sources=include_sources
        )
        return result

    except Exception as e:
        logger.error(f"Error in simple query: {e}")
        raise HTTPException(status_code=500, detail=str(e))
