"""
RAG Pipeline Orchestrator
Main pipeline that orchestrates the complete RAG workflow
"""

from typing import Dict, Optional, List
import logging
from rag_pipeline.config import rag_config
from rag_pipeline.data_ingestion import data_ingestion
from rag_pipeline.embeddings import embedding_service
from rag_pipeline.retrieval import retrieval_service
from rag_pipeline.llm_generation import llm_service

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    Complete RAG Pipeline orchestrator
    Coordinates data ingestion, retrieval, and generation
    """

    def __init__(self):
        """Initialize RAG pipeline"""
        self.config = rag_config
        self.data_ingestion = data_ingestion
        self.embedding_service = embedding_service
        self.retrieval_service = retrieval_service
        self.llm_service = llm_service

        logger.info("RAG Pipeline initialized successfully")
        self._log_pipeline_status()

    def _log_pipeline_status(self):
        """Log the current status of the pipeline"""
        try:
            collection_info = self.data_ingestion.get_collection_info()
            if "error" in collection_info:
                logger.warning(f"ChromaDB status: {collection_info['error']}")
                logger.info(f"Pipeline Status:")
                logger.info(f"  - ChromaDB: Not configured (RAG features disabled)")
                logger.info(f"  - Embedding Model: {self.config.embedding_model}")
                logger.info(f"  - LLM Model: {self.config.llm_model}")
            else:
                logger.info(f"Pipeline Status:")
                logger.info(f"  - Collection: {collection_info['name']}")
                logger.info(f"  - Documents: {collection_info['count']}")
                logger.info(f"  - Embedding Model: {self.config.embedding_model}")
                logger.info(f"  - LLM Model: {self.config.llm_model}")
        except Exception as e:
            logger.warning(f"Could not retrieve pipeline status: {e}")

    def query(
        self, question: str, top_k: Optional[int] = None, include_sources: bool = True
    ) -> Dict:
        """
        Main query method - complete RAG pipeline

        Args:
            question: User's question
            top_k: Number of documents to retrieve
            include_sources: Whether to include source documents

        Returns:
            Dictionary with answer and optional sources
        """
        try:
            logger.info(f"RAG Pipeline Query: {question[:100]}...")

            # Use LLM service to generate response (which internally uses retrieval)
            response = self.llm_service.generate_response(
                question=question, top_k=top_k, include_sources=include_sources
            )

            return response

        except Exception as e:
            logger.error(f"Error in RAG pipeline query: {e}")
            raise

    def search_only(self, query: str, top_k: Optional[int] = None) -> Dict:
        """
        Perform search without LLM generation

        Args:
            query: Search query
            top_k: Number of results

        Returns:
            Search results
        """
        try:
            logger.info(f"Search query: {query[:100]}...")

            results = self.retrieval_service.similarity_search(query=query, top_k=top_k)

            return results

        except Exception as e:
            logger.error(f"Error in search: {e}")
            raise

    def add_documents(
        self,
        documents: List[str],
        metadatas: Optional[List[Dict]] = None,
        ids: Optional[List[str]] = None,
    ) -> Dict:
        """
        Add new documents to the knowledge base

        Args:
            documents: List of document texts
            metadatas: Optional metadata
            ids: Optional document IDs

        Returns:
            Status dictionary
        """
        try:
            logger.info(f"Adding {len(documents)} documents to knowledge base...")

            result = self.data_ingestion.add_documents(
                documents=documents, metadatas=metadatas, ids=ids
            )

            return result

        except Exception as e:
            logger.error(f"Error adding documents: {e}")
            raise

    def get_collection_stats(self) -> Dict:
        """
        Get statistics about the collection

        Returns:
            Collection statistics
        """
        try:
            info = self.data_ingestion.get_collection_info()

            return {
                "collection_name": info["name"],
                "total_documents": info["count"],
                "metadata": info["metadata"],
                "embedding_model": self.config.embedding_model,
                "llm_model": self.config.llm_model,
            }

        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            raise

    def peek_documents(self, limit: int = 5) -> Dict:
        """
        Peek at sample documents in the collection

        Args:
            limit: Number of documents to peek

        Returns:
            Sample documents
        """
        try:
            return self.data_ingestion.peek_collection(limit=limit)
        except Exception as e:
            logger.error(f"Error peeking documents: {e}")
            raise

    def chat_with_context(
        self,
        question: str,
        chat_history: Optional[List[Dict]] = None,
        top_k: Optional[int] = None,
    ) -> Dict:
        """
        Chat with conversation history context

        Args:
            question: Current question
            chat_history: Previous conversation
            top_k: Number of documents to retrieve

        Returns:
            Response with answer
        """
        try:
            if chat_history:
                return self.llm_service.chat_with_history(
                    question=question, chat_history=chat_history, top_k=top_k
                )
            else:
                return self.query(question=question, top_k=top_k)

        except Exception as e:
            logger.error(f"Error in chat with context: {e}")
            raise

    def health_check(self) -> Dict:
        """
        Check health of all pipeline components

        Returns:
            Health status dictionary
        """
        try:
            health = {"status": "healthy", "components": {}}

            # Check data ingestion
            try:
                collection_info = self.data_ingestion.get_collection_info()
                health["components"]["data_ingestion"] = {
                    "status": "healthy",
                    "document_count": collection_info["count"],
                }
            except Exception as e:
                health["components"]["data_ingestion"] = {
                    "status": "unhealthy",
                    "error": str(e),
                }
                health["status"] = "degraded"

            # Check embeddings
            try:
                dim = self.embedding_service.get_embedding_dimension()
                health["components"]["embeddings"] = {
                    "status": "healthy",
                    "dimension": dim,
                }
            except Exception as e:
                health["components"]["embeddings"] = {
                    "status": "unhealthy",
                    "error": str(e),
                }
                health["status"] = "degraded"

            # Check LLM
            try:
                # Simple check - LLM is initialized
                if self.llm_service.llm:
                    health["components"]["llm"] = {
                        "status": "healthy",
                        "model": self.config.llm_model,
                    }
                else:
                    health["components"]["llm"] = {
                        "status": "unhealthy",
                        "error": "LLM not initialized",
                    }
                    health["status"] = "degraded"
            except Exception as e:
                health["components"]["llm"] = {"status": "unhealthy", "error": str(e)}
                health["status"] = "degraded"

            return health

        except Exception as e:
            logger.error(f"Error in health check: {e}")
            return {"status": "unhealthy", "error": str(e)}


# Singleton instance
rag_pipeline = RAGPipeline()
