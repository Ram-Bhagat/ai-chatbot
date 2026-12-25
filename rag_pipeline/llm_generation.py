"""
LLM Generation Module
Handles response generation using retrieved context and Google Gemini
"""

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence
from typing import Dict, Optional, List
import logging
from rag_pipeline.config import rag_config
from rag_pipeline.retrieval import retrieval_service

logger = logging.getLogger(__name__)


class LLMService:
    """
    Service for generating responses using LLM with RAG
    """

    def __init__(self):
        """Initialize LLM service"""
        self.config = rag_config
        self.llm = None
        self.retrieval_service = retrieval_service
        self._initialize_llm()

    def _initialize_llm(self):
        """Initialize Google Gemini LLM"""
        try:
            self.llm = ChatGoogleGenerativeAI(
                model=self.config.llm_model,
                google_api_key=self.config.gemini_api_key,
                temperature=self.config.llm_temperature,
            )
            logger.info(f"LLM service initialized with model: {self.config.llm_model}")
        except Exception as e:
            logger.error(f"Error initializing LLM: {e}")
            raise

    def create_rag_prompt(self) -> PromptTemplate:
        """
        Create a prompt template for RAG

        Returns:
            PromptTemplate for RAG
        """
        template = """You are a helpful AI assistant.
Use the following context from the knowledge base to answer the user's question.
If you cannot find the answer in the context, say so politely and provide general guidance if possible.

Context:
{context}

Question: {question}

Answer: Provide a helpful, accurate, and friendly response based on the context above."""

        return PromptTemplate(
            template=template, input_variables=["context", "question"]
        )

    def generate_response(
        self,
        question: str,
        top_k: Optional[int] = None,
        include_sources: bool = True,
        custom_prompt: Optional[PromptTemplate] = None,
    ) -> Dict:
        """
        Generate a response using RAG pipeline

        Args:
            question: User's question
            top_k: Number of documents to retrieve
            include_sources: Whether to include source documents
            custom_prompt: Optional custom prompt template

        Returns:
            Dictionary with answer and optional sources
        """
        try:
            logger.info(f"Processing question: {question[:100]}...")

            # Step 1: Retrieve relevant context
            logger.info("Retrieving relevant context...")
            search_results = self.retrieval_service.similarity_search(
                query=question, top_k=top_k
            )

            # Step 2: Prepare context
            context = self._prepare_context(search_results["results"])

            if not context.strip():
                logger.warning("No relevant context found")
                return {
                    "answer": "I couldn't find relevant information in the knowledge base to answer your question. Please try rephrasing your question.",
                    "sources": [] if include_sources else None,
                    "context_found": False,
                }

            # Step 3: Generate response using LLM
            logger.info("Generating response with LLM...")
            prompt = custom_prompt or self.create_rag_prompt()

            # Use LCEL (LangChain Expression Language)
            chain = prompt | self.llm

            response = chain.invoke({"context": context, "question": question})

            # Extract text from response
            if hasattr(response, "content"):
                response_text = response.content
            else:
                response_text = str(response)

            # Step 4: Format response
            result = {"answer": response_text.strip(), "context_found": True}

            if include_sources:
                result["sources"] = [
                    {
                        "content": (
                            doc["content"][:300] + "..."
                            if len(doc["content"]) > 300
                            else doc["content"]
                        ),
                        "metadata": doc["metadata"],
                        "similarity_score": doc.get("similarity_score"),
                    }
                    for doc in search_results["results"]
                ]

            logger.info("Response generated successfully")
            return result

        except Exception as e:
            logger.error(f"Error generating response: {e}")
            raise

    def _prepare_context(self, search_results: List[Dict]) -> str:
        """
        Prepare context from search results

        Args:
            search_results: List of search result dictionaries

        Returns:
            Formatted context string
        """
        context_parts = []

        for i, result in enumerate(search_results, 1):
            content = result["content"]
            metadata = result.get("metadata", {})

            # Add metadata if available
            source_info = ""
            if metadata:
                if "source" in metadata:
                    source_info = f" (Source: {metadata['source']})"
                elif "url" in metadata:
                    source_info = f" (URL: {metadata['url']})"

            context_parts.append(f"[Document {i}]{source_info}:\n{content}")

        return "\n\n".join(context_parts)

    def generate_streaming_response(self, question: str, top_k: Optional[int] = None):
        """
        Generate a streaming response (for future implementation)

        Args:
            question: User's question
            top_k: Number of documents to retrieve

        Yields:
            Response chunks
        """
        # Placeholder for streaming implementation
        # Can be implemented using LLM streaming capabilities
        raise NotImplementedError("Streaming not yet implemented")

    def chat_with_history(
        self, question: str, chat_history: List[Dict], top_k: Optional[int] = None
    ) -> Dict:
        """
        Generate response considering chat history

        Args:
            question: Current question
            chat_history: List of previous messages
            top_k: Number of documents to retrieve

        Returns:
            Response dictionary
        """
        try:
            # Combine current question with recent history for better context
            history_context = "\n".join(
                [
                    f"User: {msg['user']}\nAssistant: {msg['assistant']}"
                    for msg in chat_history[-3:]  # Last 3 exchanges
                ]
            )

            # Create enhanced prompt with history
            template = """You are a helpful AI assistant.
Use the following context and conversation history to answer the question.

Context from knowledge base:
{context}

Conversation History:
{history}

Current Question: {question}

Answer: Provide a helpful response that considers both the context and conversation history."""

            prompt = PromptTemplate(
                template=template, input_variables=["context", "history", "question"]
            )

            # Get relevant context
            search_results = self.retrieval_service.similarity_search(
                query=question, top_k=top_k
            )

            context = self._prepare_context(search_results["results"])

            # Generate response using LCEL
            chain = prompt | self.llm
            response = chain.invoke(
                {"context": context, "history": history_context, "question": question}
            )

            # Extract text from response
            if hasattr(response, "content"):
                response_text = response.content
            else:
                response_text = str(response)

            return {
                "answer": response_text.strip(),
                "sources": search_results["results"],
            }

        except Exception as e:
            logger.error(f"Error in chat with history: {e}")
            raise


# Singleton instance
llm_service = LLMService()
