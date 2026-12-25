# AI Chatbot with FastAPI, RAG & Google Gemini

A learning-focused **AI Chatbot API** built with **FastAPI**, **LangChain**, **ChromaDB**, **MongoDB**, and **Google Gemini** (`gemini-2.5-flash` + `text-embedding-004`).

It demonstrates how to combine **Retrieval-Augmented Generation (RAG)** with a **MongoDB-backed fallback** so the chatbot answers from your knowledge base first and gracefully falls back to general context-aware responses when needed.

---

## Architecture

```mermaid
flowchart LR
    Client([Client / Frontend]) -->|POST /api/chat| API[FastAPI Router]
    API -->|1. Query Vector Store| RAG[RAG Pipeline]
    RAG -->|Embed + Search| Chroma[(ChromaDB)]
    Chroma -->|Context Found| LLM[Gemini 2.5 Flash]
    RAG -->|No Context / Fallback| AI[AIService + MongoDB]
    AI --> LLM
    LLM --> Client
```

---

## Project Structure

| Path | Purpose |
| :--- | :--- |
| `app/main.py` | FastAPI app entrypoint, CORS middleware, lifespan DB/context setup, `/health` |
| `app/config.py` | Pydantic `BaseSettings` loading `.env` variables |
| `app/database.py` | MongoDB client and knowledge-base context loaders |
| `app/models.py` | Pydantic request/response schemas with message validation |
| `app/services/ai_service.py` | LangChain `ChatGoogleGenerativeAI` fallback service + quick greeting responses |
| `app/routes/chat.py` | `POST /api/chat` (RAG-first with automatic fallback) |
| `app/routes/rag.py` | Dedicated `/api/rag/*` endpoints (`query`, `search`, `chat`, `add-documents`, `stats`, `peek`, `health`) |
| `app/utils/rag_helper.py` | Helper utilities for RAG formatting and context |
| `rag_pipeline/` | Modular RAG components (`config.py`, `embeddings.py`, `data_ingestion.py`, `retrieval.py`, `llm_generation.py`, `pipeline.py`) |
| `tests/` | Unit & API tests using `pytest` and FastAPI `TestClient` |

---

## Quickstart

**Prerequisites:** Python 3.10+, a [Google Gemini API key](https://ai.google.dev/), and a MongoDB instance (local or Atlas). ChromaDB can run locally or via Chroma Cloud.

### 1. Clone & Create Virtual Environment
```bash
git clone https://github.com/<your-username>/ai-chatbot.git
cd ai-chatbot

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables
```bash
cp .env.example .env
# Optional: append RAG settings from rag_config.env.example to .env
```
Fill in `GEMINI_API_KEY`, `MONGODB_URI`, and (if using ChromaDB) your `CHROMA_*` settings in `.env`.

### 4. Run the Server
```bash
uvicorn app.main:app --reload
```
Interactive API docs will be available at `http://127.0.0.1:8000/docs`.

---

## Running Tests

Tests mock external services (MongoDB, ChromaDB, Gemini) so you can verify all routes and validation locally without live API keys:
```bash
pytest -v
```
