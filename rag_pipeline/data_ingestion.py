"""
Data Ingestion Module
Handles reading data from existing ChromaDB collection and adding new data
"""

import chromadb
from chromadb.config import Settings
from typing import List, Dict, Optional
import logging
from rag_pipeline.config import rag_config

logger = logging.getLogger(__name__)


class DataIngestion:
    """
    Handles data ingestion and retrieval from ChromaDB collection
    """

    def __init__(self):
        """Initialize ChromaDB client configuration (lazy connection)"""
        self.config = rag_config
        self.client = None
        self.collection = None
        self._connected = False

    @property
    def is_configured(self) -> bool:
        """Check if ChromaDB is properly configured"""
        return bool(
            self.config.chroma_api_key
            or self.config.chroma_persist_directory
            or self.config.chroma_host
        )

    def ensure_connected(self):
        """Ensure ChromaDB connection is established (lazy initialization)"""
        if not self._connected:
            self._connect_to_chroma()
            self._connected = True

    def _connect_to_chroma(self):
        """Connect to ChromaDB (cloud or local) and get the existing collection"""
        if not self.is_configured:
            logger.warning(
                "ChromaDB is not configured. RAG features will be disabled. "
                "Set CHROMA_API_KEY (for cloud) or CHROMA_PERSIST_DIRECTORY/CHROMA_HOST (for local)"
            )
            return

        try:
            # Check if using cloud mode
            if self.config.is_cloud_mode:
                logger.info("Connecting to ChromaDB Cloud...")

                # Use CloudClient for ChromaDB Cloud
                self.client = chromadb.CloudClient(
                    api_key=self.config.chroma_api_key,
                    tenant=self.config.chroma_tenant,
                    database=self.config.chroma_database,
                )

                logger.info(
                    f"Connected to ChromaDB Cloud - "
                    f"Tenant: {self.config.chroma_tenant}, "
                    f"Database: {self.config.chroma_database}"
                )
            else:
                # Local persistent client
                logger.info("Connecting to local ChromaDB...")

                if self.config.chroma_persist_directory:
                    # Persistent local storage
                    self.client = chromadb.PersistentClient(
                        path=self.config.chroma_persist_directory
                    )
                elif self.config.chroma_host and self.config.chroma_port:
                    # Remote HTTP client (local server)
                    self.client = chromadb.HttpClient(
                        host=self.config.chroma_host, port=self.config.chroma_port
                    )
                else:
                    raise ValueError(
                        "Either CHROMA_API_KEY (for cloud) or "
                        "CHROMA_PERSIST_DIRECTORY/CHROMA_HOST (for local) must be set"
                    )

            # Get the existing collection
            self.collection = self.client.get_collection(
                name=self.config.chroma_collection_name
            )

            logger.info(
                f"Successfully connected to ChromaDB collection: "
                f"{self.config.chroma_collection_name}"
            )
            logger.info(f"Collection contains {self.collection.count()} documents")

        except Exception as e:
            logger.error(f"Error connecting to ChromaDB: {e}")
            logger.error(
                "Please verify:\n"
                "  - CHROMA_API_KEY is correct (starts with 'ck-')\n"
                "  - CHROMA_TENANT is correct (UUID format)\n"
                "  - CHROMA_DATABASE is correct (e.g., 'chatbot_db')\n"
                "  - CHROMA_COLLECTION_NAME matches your collection\n"
                "  - Collection exists in your ChromaDB instance"
            )
            raise

    def get_collection_info(self) -> Dict:
        """
        Get information about the collection

        Returns:
            Dictionary with collection metadata
        """
        self.ensure_connected()
        if not self.collection:
            return {"error": "ChromaDB not configured", "count": 0}
        try:
            count = self.collection.count()
            metadata = self.collection.metadata

            return {
                "name": self.config.chroma_collection_name,
                "count": count,
                "metadata": metadata,
            }
        except Exception as e:
            logger.error(f"Error getting collection info: {e}")
            raise

    def get_all_documents(self, limit: Optional[int] = None, offset: int = 0) -> Dict:
        """
        Retrieve all documents from the collection

        Args:
            limit: Maximum number of documents to retrieve
            offset: Number of documents to skip

        Returns:
            Dictionary containing documents, embeddings, and metadata
        """
        self.ensure_connected()
        if not self.collection:
            return {"error": "ChromaDB not configured", "ids": []}
        try:
            # Get all data from collection
            results = self.collection.get(
                limit=limit,
                offset=offset,
                include=["documents", "metadatas", "embeddings"],
            )

            logger.info(f"Retrieved {len(results['ids'])} documents from collection")
            return results

        except Exception as e:
            logger.error(f"Error retrieving documents: {e}")
            raise

    def add_documents(
        self,
        documents: List[str],
        metadatas: Optional[List[Dict]] = None,
        ids: Optional[List[str]] = None,
    ) -> Dict:
        """
        Add new documents to the collection

        Args:
            documents: List of document texts
            metadatas: Optional list of metadata dictionaries
            ids: Optional list of document IDs

        Returns:
            Status dictionary
        """
        self.ensure_connected()
        if not self.collection:
            return {"error": "ChromaDB not configured"}
        try:
            # Generate IDs if not provided
            if ids is None:
                import uuid

                ids = [str(uuid.uuid4()) for _ in documents]

            # Add documents to collection
            self.collection.add(documents=documents, metadatas=metadatas, ids=ids)

            logger.info(f"Added {len(documents)} documents to collection")

            return {
                "status": "success",
                "added_count": len(documents),
                "total_count": self.collection.count(),
            }

        except Exception as e:
            logger.error(f"Error adding documents: {e}")
            raise

    def delete_documents(self, ids: List[str]) -> Dict:
        """
        Delete documents from the collection

        Args:
            ids: List of document IDs to delete

        Returns:
            Status dictionary
        """
        self.ensure_connected()
        if not self.collection:
            return {"error": "ChromaDB not configured"}
        try:
            self.collection.delete(ids=ids)

            logger.info(f"Deleted {len(ids)} documents from collection")

            return {
                "status": "success",
                "deleted_count": len(ids),
                "total_count": self.collection.count(),
            }

        except Exception as e:
            logger.error(f"Error deleting documents: {e}")
            raise

    def update_documents(
        self,
        ids: List[str],
        documents: Optional[List[str]] = None,
        metadatas: Optional[List[Dict]] = None,
    ) -> Dict:
        """
        Update existing documents in the collection

        Args:
            ids: List of document IDs to update
            documents: Optional new document texts
            metadatas: Optional new metadata

        Returns:
            Status dictionary
        """
        self.ensure_connected()
        if not self.collection:
            return {"error": "ChromaDB not configured"}
        try:
            self.collection.update(ids=ids, documents=documents, metadatas=metadatas)

            logger.info(f"Updated {len(ids)} documents in collection")

            return {
                "status": "success",
                "updated_count": len(ids),
                "total_count": self.collection.count(),
            }

        except Exception as e:
            logger.error(f"Error updating documents: {e}")
            raise

    def peek_collection(self, limit: int = 10) -> Dict:
        """
        Peek at the first few documents in the collection

        Args:
            limit: Number of documents to peek at

        Returns:
            Dictionary with sample documents
        """
        self.ensure_connected()
        if not self.collection:
            return {"error": "ChromaDB not configured"}
        try:
            results = self.collection.peek(limit=limit)

            return {
                "sample_count": len(results["ids"]),
                "total_count": self.collection.count(),
                "documents": results["documents"],
                "metadatas": results["metadatas"],
                "ids": results["ids"],
            }

        except Exception as e:
            logger.error(f"Error peeking collection: {e}")
            raise


# Singleton instance
data_ingestion = DataIngestion()
