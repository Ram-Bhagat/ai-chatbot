"""Pytest configuration and shared fixtures for testing the AI Chatbot API."""

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

# Ensure project root is importable
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Set dummy env vars before importing app/settings so tests run without a real .env
os.environ.setdefault("MONGODB_URI", "mongodb://localhost:27017")
os.environ.setdefault("GEMINI_API_KEY", "test-dummy-gemini-key")


@pytest.fixture()
def client():
    """Create a FastAPI TestClient with MongoDB lifespan calls mocked out."""
    from fastapi.testclient import TestClient
    from app import main

    with (
        patch.object(main.db, "connect", return_value=None),
        patch.object(main.db, "disconnect", return_value=None),
        patch.object(main.ai_service, "load_context", return_value=None),
    ):
        with TestClient(main.app) as test_client:
            yield test_client
