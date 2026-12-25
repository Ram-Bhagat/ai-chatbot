"""
Retrieval Module
Handles similarity search and document retrieval from ChromaDB
"""

from typing import List, Dict, Optional
import logging
from rag_pipeline.data_ingestion import data_ingestion
from rag_pipeline.embeddings import embedding_service
from rag_pipeline.config import rag_config

logger = logging.getLogger(__name__)


class RetrievalService:
    """
    Service for retrieving relevant documents using similarity search
    """

    def __init__(self):
        """Initialize retrieval service"""
        self.config = rag_config
        self.data_ingestion = data_ingestion
        self.embedding_service = embedding_service
        logger.info("Retrieval service initialized")

    @property
    def collection(self):
        """Lazily get collection from data_ingestion"""
        self.data_ingestion.ensure_connected()
        return self.data_ingestion.collection

    def similarity_search(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter_metadata: Optional[Dict] = None,
    ) -> Dict:
        """
        Perform similarity search on the collection

        Args:
            query: Search query text
            top_k: Number of results to return (default from config)
            filter_metadata: Optional metadata filter

        Returns:
            Dictionary with search results
        """
        try:
            # Check if collection is available
            if not self.collection:
                logger.warning("ChromaDB not configured, returning empty results")
                return {"query": query, "total_results": 0, "results": []}

            # Use config default if top_k not specified
            if top_k is None:
                top_k = self.config.top_k_results

            # Generate query embedding
            logger.info(f"Generating embedding for query: {query[:100]}...")
            query_embedding = self.embedding_service.embed_text(query)

            # Perform similarity search
            logger.info(f"Searching for top {top_k} similar documents...")
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=filter_metadata,
                include=["documents", "metadatas", "distances"],
            )

            # Format results
            formatted_results = self._format_results(results, query)

            logger.info(f"Found {len(formatted_results['results'])} relevant documents")

            return formatted_results

        except Exception as e:
            logger.error(f"Error performing similarity search: {e}")
            raise

    def _format_results(self, raw_results: Dict, query: str) -> Dict:
        """
        Format raw ChromaDB results into a cleaner structure

        Args:
            raw_results: Raw results from ChromaDB
            query: Original query

        Returns:
            Formatted results dictionary
        """
        results = []

        # ChromaDB returns lists of lists, take the first list
        documents = raw_results["documents"][0] if raw_results["documents"] else []
        metadatas = raw_results["metadatas"][0] if raw_results["metadatas"] else []
        distances = raw_results["distances"][0] if raw_results["distances"] else []
        ids = raw_results["ids"][0] if raw_results["ids"] else []

        for i, doc in enumerate(documents):
            result = {
                "id": ids[i] if i < len(ids) else None,
                "content": doc,
                "metadata": metadatas[i] if i < len(metadatas) else {},
                "distance": distances[i] if i < len(distances) else None,
                "similarity_score": 1 - distances[i] if i < len(distances) else None,
            }
            results.append(result)

        return {"query": query, "total_results": len(results), "results": results}

    def get_relevant_context(
        self, query: str, top_k: Optional[int] = None, max_context_length: int = 4000
    ) -> str:
        """
        Get relevant context as a single concatenated string

        Args:
            query: Search query
            top_k: Number of documents to retrieve
            max_context_length: Maximum length of context string

        Returns:
            Concatenated context string
        """
        try:
            # Get similar documents
            search_results = self.similarity_search(query, top_k)

            # Concatenate documents
            context_parts = []
            current_length = 0

            for result in search_results["results"]:
                content = result["content"]

                # Check if adding this would exceed max length
                if current_length + len(content) > max_context_length:
                    # Add truncated version
                    remaining = max_context_length - current_length
                    if remaining > 100:  # Only add if meaningful space left
                        context_parts.append(content[:remaining] + "...")
                    break

                context_parts.append(content)
                current_length += len(content)

            context = "\n\n---\n\n".join(context_parts)

            logger.info(
                f"Generated context of {len(context)} characters "
                f"from {len(context_parts)} documents"
            )

            return context

        except Exception as e:
            logger.error(f"Error getting relevant context: {e}")
            raise

    def hybrid_search(
        self,
        query: str,
        keywords: Optional[List[str]] = None,
        top_k: Optional[int] = None,
    ) -> Dict:
        """
        Perform hybrid search combining semantic and keyword search

        Args:
            query: Semantic search query
            keywords: Optional keywords for filtering
            top_k: Number of results

        Returns:
            Search results
        """
        try:
            # For now, implement basic semantic search
            # Can be extended with keyword filtering
            filter_metadata = None

            if keywords:
                # This is a placeholder - actual implementation depends on metadata structure
                logger.info(f"Applying keyword filters: {keywords}")
                # filter_metadata = {"keywords": {"$in": keywords}}

            return self.similarity_search(query, top_k, filter_metadata)

        except Exception as e:
            logger.error(f"Error performing hybrid search: {e}")
            raise


# Singleton instance
retrieval_service = RetrievalService()
