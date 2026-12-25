"""Unit and API tests for health, chat, validation, and RAG endpoints."""

from unittest.mock import MagicMock, patch


def test_health_check(client):
    """GET /health returns 200 and healthy status."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "running" in data["message"].lower()


def test_chat_validation_rejects_empty_message(client):
    """POST /api/chat rejects whitespace-only messages with 422."""
    response = client.post("/api/chat", json={"message": "   "})
    assert response.status_code == 422


def test_chat_validation_rejects_too_long_message(client):
    """POST /api/chat rejects messages over 200 characters with 422."""
    response = client.post("/api/chat", json={"message": "a" * 201})
    assert response.status_code == 422


def test_chat_uses_rag_when_context_found(client):
    """POST /api/chat returns the RAG answer when context_found is True."""
    mock_rag_result = {"answer": "RAG answer from knowledge base.", "context_found": True}
    with patch("app.routes.chat.rag_pipeline.query", return_value=mock_rag_result) as mock_query:
        response = client.post(
            "/api/chat",
            json={"message": "What services do you offer?", "conversation_id": "conv-1"},
        )

    assert response.status_code == 200
    assert response.json() == {
        "response": "RAG answer from knowledge base.",
        "conversation_id": "conv-1",
    }
    mock_query.assert_called_once()


def test_chat_falls_back_to_ai_service_when_rag_has_no_context(client):
    """POST /api/chat falls back to ai_service when RAG finds no context."""
    with (
        patch("app.routes.chat.rag_pipeline.query", return_value={"answer": "", "context_found": False}),
        patch("app.routes.chat.ai_service.generate_response", return_value="Fallback AI reply") as mock_ai,
    ):
        response = client.post("/api/chat", json={"message": "Tell me something"})

    assert response.status_code == 200
    assert response.json()["response"] == "Fallback AI reply"
    mock_ai.assert_called_once_with("Tell me something")


def test_ai_service_quick_greeting_no_llm_call():
    """AIService returns canned greeting without invoking the LLM."""
    from app.services.ai_service import ai_service

    with patch.object(ai_service, "model") as mock_model:
        reply = ai_service.generate_response("hello")
        assert "hello" in reply.lower()
        mock_model.invoke.assert_not_called()


def test_rag_query_endpoint(client):
    """POST /api/rag/query returns structured QueryResponse."""
    mock_result = {
        "answer": "FastAPI is a modern Python web framework.",
        "context_found": True,
        "sources": [{"content": "FastAPI docs", "metadata": {"source": "docs"}}],
    }
    with patch("app.routes.rag.rag_pipeline.query", return_value=mock_result):
        response = client.post(
            "/api/rag/query",
            json={"question": "What is FastAPI?", "top_k": 3, "include_sources": True},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "FastAPI is a modern Python web framework."
    assert data["context_found"] is True
    assert len(data["sources"]) == 1


def test_rag_health_endpoint(client):
    """GET /api/rag/health returns pipeline status."""
    with patch(
        "app.routes.rag.rag_pipeline.health_check",
        return_value={"status": "healthy", "chromadb": "ok"},
    ):
        response = client.get("/api/rag/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
