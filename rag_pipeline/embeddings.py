"""
Embedding Module
Handles text embedding generation using Google Gemini embeddings
"""

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from typing import List, Union
import logging
from rag_pipeline.config import rag_config

logger = logging.getLogger(__name__)


class EmbeddingService:
    """
    Service for generating embeddings using Google Gemini
    """

    def __init__(self):
        """Initialize the embedding model"""
        self.config = rag_config
        self.embeddings = None
        self._initialize_embeddings()

    def _initialize_embeddings(self):
        """Initialize Google Gemini embeddings"""
        try:
            self.embeddings = GoogleGenerativeAIEmbeddings(
                model=self.config.embedding_model,
                google_api_key=self.config.gemini_api_key,
            )
            logger.info(
                f"Embedding service initialized with model: "
                f"{self.config.embedding_model}"
            )
        except Exception as e:
            logger.error(f"Error initializing embeddings: {e}")
            raise

    def embed_text(self, text: str) -> List[float]:
        """
        Generate embedding for a single text

        Args:
            text: Text to embed

        Returns:
            List of embedding values
        """
        try:
            embedding = self.embeddings.embed_query(text)
            logger.debug(f"Generated embedding for text of length {len(text)}")
            return embedding
        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            raise

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts

        Args:
            texts: List of texts to embed

        Returns:
            List of embedding vectors
        """
        try:
            embeddings = self.embeddings.embed_documents(texts)
            logger.info(f"Generated embeddings for {len(texts)} texts")
            return embeddings
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise

    def get_embedding_dimension(self) -> int:
        """
        Get the dimension of the embedding vectors

        Returns:
            Embedding dimension
        """
        try:
            # Generate a sample embedding to get dimension
            sample_embedding = self.embed_text("sample text")
            dimension = len(sample_embedding)
            logger.info(f"Embedding dimension: {dimension}")
            return dimension
        except Exception as e:
            logger.error(f"Error getting embedding dimension: {e}")
            raise


# Singleton instance
embedding_service = EmbeddingService()
