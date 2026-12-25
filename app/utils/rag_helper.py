"""
RAG (Retrieval Augmented Generation) Helper Module
This module provides utilities for document processing, embedding, and retrieval using ChromaDB and LangChain.
"""

import os
from typing import List, Optional
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
)


class RAGHelper:
    """Helper class for RAG operations with ChromaDB"""

    def __init__(
        self,
        api_key: str,
        persist_directory: str = "./chroma_db",
        collection_name: str = "documents",
        model_name: str = "gemini-2.0-flash-exp",
    ):
        """
        Initialize RAG Helper

        Args:
            api_key: Google API key for Gemini
            persist_directory: Directory to persist ChromaDB data
            collection_name: Name of the ChromaDB collection
            model_name: Gemini model name to use
        """
        self.api_key = api_key
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.model_name = model_name

        # Initialize embeddings
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001", google_api_key=api_key
        )

        # Initialize LLM
        self.llm = ChatGoogleGenerativeAI(
            model=model_name, google_api_key=api_key, temperature=0.7
        )

        # Initialize or load vector store
        self.vectorstore = None
        self._load_or_create_vectorstore()

    def _load_or_create_vectorstore(self):
        """Load existing vectorstore or create a new one"""
        if os.path.exists(self.persist_directory):
            self.vectorstore = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings,
                collection_name=self.collection_name,
            )
        else:
            # Create empty vectorstore
            self.vectorstore = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings,
                collection_name=self.collection_name,
            )

    def load_document(self, file_path: str) -> List[Document]:
        """
        Load a document based on file extension

        Args:
            file_path: Path to the document file

        Returns:
            List of Document objects
        """
        file_extension = os.path.splitext(file_path)[1].lower()

        if file_extension == ".pdf":
            loader = PyPDFLoader(file_path)
        elif file_extension == ".docx":
            loader = Docx2txtLoader(file_path)
        elif file_extension == ".txt":
            loader = TextLoader(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_extension}")

        return loader.load()

    def split_documents(
        self,
        documents: List[Document],
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> List[Document]:
        """
        Split documents into smaller chunks

        Args:
            documents: List of documents to split
            chunk_size: Size of each chunk
            chunk_overlap: Overlap between chunks

        Returns:
            List of split documents
        """
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
        return text_splitter.split_documents(documents)

    def add_documents(
        self,
        documents: List[Document],
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        """
        Add documents to the vector store

        Args:
            documents: List of documents to add
            chunk_size: Size of each chunk
            chunk_overlap: Overlap between chunks
        """
        # Split documents
        splits = self.split_documents(documents, chunk_size, chunk_overlap)

        # Add to vectorstore
        self.vectorstore.add_documents(splits)

        # Persist the vectorstore
        self.vectorstore.persist()

    def add_texts(self, texts: List[str], metadatas: Optional[List[dict]] = None):
        """
        Add raw texts to the vector store

        Args:
            texts: List of text strings to add
            metadatas: Optional list of metadata dictionaries
        """
        self.vectorstore.add_texts(texts, metadatas=metadatas)
        self.vectorstore.persist()

    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """
        Perform similarity search

        Args:
            query: Search query
            k: Number of results to return

        Returns:
            List of similar documents
        """
        return self.vectorstore.similarity_search(query, k=k)

    def create_qa_chain(self, chain_type: str = "stuff"):
        """
        Create a RetrievalQA chain

        Args:
            chain_type: Type of chain to create ("stuff", "map_reduce", etc.)

        Returns:
            RetrievalQA chain
        """
        retriever = self.vectorstore.as_retriever(search_kwargs={"k": 4})

        qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type=chain_type,
            retriever=retriever,
            return_source_documents=True,
        )

        return qa_chain

    def query(self, question: str, return_sources: bool = True) -> dict:
        """
        Query the RAG system

        Args:
            question: Question to ask
            return_sources: Whether to return source documents

        Returns:
            Dictionary with answer and optionally source documents
        """
        qa_chain = self.create_qa_chain()
        result = qa_chain({"query": question})

        response = {
            "answer": result["result"],
        }

        if return_sources and "source_documents" in result:
            response["sources"] = [
                {"content": doc.page_content, "metadata": doc.metadata}
                for doc in result["source_documents"]
            ]

        return response

    def delete_collection(self):
        """Delete the entire collection"""
        self.vectorstore.delete_collection()

    def get_collection_count(self) -> int:
        """Get the number of documents in the collection"""
        return self.vectorstore._collection.count()


# Example usage
if __name__ == "__main__":
    # Initialize RAG Helper
    rag = RAGHelper(
        api_key="your-api-key-here",
        persist_directory="./chroma_db",
        collection_name="my_documents",
    )

    # Add some sample texts
    sample_texts = [
        "LangChain is a framework for developing applications powered by language models.",
        "ChromaDB is an open-source embedding database for AI applications.",
        "RAG stands for Retrieval Augmented Generation, a technique to enhance LLM responses.",
    ]

    rag.add_texts(sample_texts)

    # Query the system
    result = rag.query("What is RAG?")
    print(f"Answer: {result['answer']}")
    print(f"Sources: {result.get('sources', [])}")
