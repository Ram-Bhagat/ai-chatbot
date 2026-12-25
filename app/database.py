"""
MongoDB database connection and data fetching utilities.
"""

from pymongo import MongoClient
from typing import Dict, List, Any, Optional
from app.config import settings
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Database:
    """MongoDB database handler."""

    def __init__(self):
        """Initialize MongoDB client."""
        self.client: Optional[MongoClient] = None
        self.db = None

    def connect(self):
        """Establish connection to MongoDB."""
        try:
            self.client = MongoClient(
                settings.mongodb_uri, serverSelectionTimeoutMS=10000, tls=True
            )
            # Test connection
            self.client.admin.command("ping")
            self.db = self.client[settings.database_name]
            logger.info("Successfully connected to MongoDB")
        except Exception as e:
            logger.error(f"Failed to connect to MongoDB: {e}")
            raise

    def disconnect(self):
        """Close MongoDB connection."""
        if self.client:
            self.client.close()
            logger.info("Disconnected from MongoDB")

    def get_all_services(self) -> List[Dict[str, Any]]:
        """Fetch all service details from MongoDB."""
        try:
            services = list(self.db.service_details.find({}, {"_id": 0}))
            logger.info(f"Fetched {len(services)} services from database")
            return services
        except Exception as e:
            logger.error(f"Error fetching services: {e}")
            return []

    def get_content(self) -> Optional[Dict[str, Any]]:
        """Fetch home page content from MongoDB."""
        try:
            content = self.db.content.find_one(
                {"type": "home_page", "page": "home", "isActive": True}, {"_id": 0}
            )
            logger.info("Fetched home page content from database")
            return content
        except Exception as e:
            logger.error(f"Error fetching content: {e}")
            return None

    def get_metadata(self) -> Optional[Dict[str, Any]]:
        """Fetch site metadata from MongoDB."""
        try:
            metadata = self.db.metadata.find_one({"type": "site_metadata"}, {"_id": 0})
            logger.info("Fetched metadata from database")
            return metadata
        except Exception as e:
            logger.error(f"Error fetching metadata: {e}")
            return None

    def get_all_services_details(self) -> List[Dict[str, Any]]:
        """Fetch all service details from MongoDB."""
        try:
            services = list(self.db.service_details.find({}, {"_id": 0}))
            logger.info(f"Fetched {len(services)} services from database")
            return services
        except Exception as e:
            logger.error(f"Error fetching services: {e}")
            return []

    def get_all_website_data(self) -> Dict[str, Any]:
        """
        Fetch all relevant website data for AI context.
        Returns a dictionary with services, content, and metadata.
        """
        return {
            "services": self.get_all_services(),
            "content": self.get_content(),
            "metadata": self.get_metadata(),
            "services_details": self.get_all_services_details(),
        }


# Global database instance
db = Database()
