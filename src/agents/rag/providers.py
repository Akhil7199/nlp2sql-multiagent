"""
AI Index and Search Provider Interfaces
========================================

Abstract interfaces for AI Index and AI Search providers.
Follows the Strategy and Dependency Injection patterns for AI systems design.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from src.agents.rag.models import RetrievedChunk


class AIIndexProvider(ABC):
    """
    Abstract interface for AI Index providers.
    
    This interface allows the RAG agent to work with any AI index provider
    (Azure Cognitive Search, Pinecone, Weaviate, Qdrant, etc.)
    """
    
    @abstractmethod
    def search(
        self,
        query_vector: List[float],
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        vector_field: Optional[str] = None
    ) -> List[RetrievedChunk]:
        """
        Perform vector similarity search on the index.
        
        Args:
            query_vector: Query embedding vector
            top_k: Number of results to return
            filters: Optional metadata filters
            vector_field: Name of the vector field to search
            
        Returns:
            List of retrieved chunks with scores
        """
        pass
    
    @abstractmethod
    def hybrid_search(
        self,
        query_vector: List[float],
        query_text: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        vector_field: Optional[str] = None,
        text_fields: Optional[List[str]] = None,
        alpha: float = 0.7
    ) -> List[RetrievedChunk]:
        """
        Perform hybrid (vector + keyword) search on the index.
        
        Args:
            query_vector: Query embedding vector
            query_text: Query text for keyword search
            top_k: Number of results to return
            filters: Optional metadata filters
            vector_field: Name of the vector field to search
            text_fields: List of text field names for keyword search
            alpha: Weight for vector search (0-1), (1-alpha) for keyword search
            
        Returns:
            List of retrieved chunks with combined scores
        """
        pass
    
    @abstractmethod
    def keyword_search(
        self,
        query_text: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        text_fields: Optional[List[str]] = None
    ) -> List[RetrievedChunk]:
        """
        Perform keyword/text search on the index.
        
        Args:
            query_text: Query text for keyword search
            top_k: Number of results to return
            filters: Optional metadata filters
            text_fields: List of text field names for keyword search
            
        Returns:
            List of retrieved chunks with scores
        """
        pass
    
    @abstractmethod
    def get_index_name(self) -> str:
        """Get the name of the index."""
        pass
    
    @abstractmethod
    def get_vector_fields(self) -> List[str]:
        """Get list of vector field names in the index."""
        pass
    
    @abstractmethod
    def get_text_fields(self) -> List[str]:
        """Get list of searchable text field names in the index."""
        pass


class AISearchProvider(ABC):
    """
    Abstract interface for AI Search providers.
    
    This interface allows the RAG agent to work with any AI search provider
    for semantic and hybrid search capabilities.
    """
    
    @abstractmethod
    def semantic_search(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[RetrievedChunk]:
        """
        Perform semantic search.
        
        Args:
            query: Search query
            top_k: Number of results to return
            filters: Optional metadata filters
            
        Returns:
            List of retrieved chunks
        """
        pass
    
    @abstractmethod
    def get_provider_name(self) -> str:
        """Get the name of the search provider."""
        pass


class EmbeddingProvider(ABC):
    """
    Abstract interface for embedding providers.
    
    This interface allows the RAG agent to work with any embedding provider
    (OpenAI, Azure OpenAI, Cohere, HuggingFace, etc.)
    """
    
    @abstractmethod
    def embed_query(self, text: str) -> List[float]:
        """
        Generate embedding for a query text.
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector
        """
        pass
    
    @abstractmethod
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple documents.
        
        Args:
            texts: List of texts to embed
            
        Returns:
            List of embedding vectors
        """
        pass
    
    @abstractmethod
    def get_dimension(self) -> int:
        """Get the dimension of the embeddings."""
        pass
    
    @abstractmethod
    def get_provider_name(self) -> str:
        """Get the name of the embedding provider."""
        pass


class LLMProvider(ABC):
    """
    Abstract interface for LLM providers.
    
    This interface allows the RAG agent to work with any LLM provider
    (OpenAI, Azure OpenAI, Anthropic, etc.)
    """
    
    @abstractmethod
    def generate(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 2000,
        **kwargs
    ) -> str:
        """
        Generate text using the LLM.
        
        Args:
            messages: List of message dictionaries with 'role' and 'content'
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            **kwargs: Additional provider-specific parameters
            
        Returns:
            Generated text
        """
        pass
    
    @abstractmethod
    def get_provider_name(self) -> str:
        """Get the name of the LLM provider."""
        pass
    
    @abstractmethod
    def get_model_name(self) -> str:
        """Get the name of the LLM model."""
        pass
