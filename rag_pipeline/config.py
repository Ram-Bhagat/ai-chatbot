"""
RAG Pipeline Configuration
Centralized configuration for the RAG pipeline components
"""

import os
from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional

load_dotenv()


class RAGConfig(BaseSettings):
    """RAG Pipeline Configuration"""

    # Google Gemini API
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")

    # ChromaDB Configuration - Cloud/Remote
    chroma_api_key: Optional[str] = os.getenv("CHROMA_API_KEY")
    chroma_tenant: Optional[str] = os.getenv("CHROMA_TENANT", "default_tenant")
    chroma_database: Optional[str] = os.getenv("CHROMA_DATABASE", "default_database")
    chroma_collection_name: str = os.getenv("CHROMA_COLLECTION_NAME", "knowledge_base")

    # ChromaDB Configuration - Local (fallback)
    chroma_host: Optional[str] = os.getenv("CHROMA_HOST")
    chroma_port: Optional[int] = (
        int(os.getenv("CHROMA_PORT", "8000")) if os.getenv("CHROMA_PORT") else None
    )
    chroma_persist_directory: Optional[str] = os.getenv("CHROMA_PERSIST_DIRECTORY")

    # ChromaDB Mode Detection
    @property
    def is_cloud_mode(self) -> bool:
        """Check if using cloud ChromaDB"""
        return bool(self.chroma_api_key)

    # Embedding Model
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "models/text-embedding-004")

    # Custom Embedding Model ID (if using ChromaDB's embedding)
    chroma_embedding_model_id: Optional[str] = os.getenv("CHROMA_EMBEDDING_MODEL_ID")

    # LLM Model
    llm_model: str = os.getenv("LLM_MODEL", "gemini-2.5-flash")
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.7"))

    # RAG Settings
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    top_k_results: int = int(os.getenv("TOP_K_RESULTS", "4"))

    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=False,
        extra="ignore",  # Ignore extra fields from .env
    )


# Global config instance
rag_config = RAGConfig()
