"""
Retrieval Strategies
====================

Concrete implementations of retrieval strategies using Strategy pattern.
"""

from typing import List, Optional, Dict, Any
from src.agents.rag.base import RetrieverStrategy
from src.agents.rag.models import RetrievedChunk


class VectorRetrievalStrategy(RetrieverStrategy):
    """
    Vector similarity-based retrieval strategy.
    Uses embeddings for semantic search.
    
    Supports both new provider interfaces (AIIndexProvider, EmbeddingProvider)
    and legacy interfaces (vector_store, embedding_model) for backward compatibility.
    """
    
    def __init__(self, vector_store_or_provider: Any, embedding_model_or_provider: Any):
        """
        Initialize vector retrieval strategy.
        
        Args:
            vector_store_or_provider: AIIndexProvider instance (new) or vector_store (legacy)
            embedding_model_or_provider: EmbeddingProvider instance (new) or embedding_model (legacy)
        """
        self.vector_store_or_provider = vector_store_or_provider
        self.embedding_model_or_provider = embedding_model_or_provider
        
        # Detect interface type
        from src.agents.rag.providers import AIIndexProvider, EmbeddingProvider
        self.uses_new_interface = (
            isinstance(vector_store_or_provider, AIIndexProvider) and
            isinstance(embedding_model_or_provider, EmbeddingProvider)
        )
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[RetrievedChunk]:
        """
        Retrieve chunks using vector similarity.
        
        Args:
            query: User query
            top_k: Number of results
            filters: Metadata filters
            
        Returns:
            List of retrieved chunks
        """
        if self.uses_new_interface:
            # Use new provider interface
            ai_index_provider = self.vector_store_or_provider
            embedding_provider = self.embedding_model_or_provider
            
            # Generate query embedding
            query_embedding = embedding_provider.embed_query(query)
            
            # Get vector field name
            vector_fields = ai_index_provider.get_vector_fields()
            vector_field = vector_fields[0] if vector_fields else None
            
            # Search using AI Index provider
            chunks = ai_index_provider.search(
                query_vector=query_embedding,
                top_k=top_k,
                filters=filters,
                vector_field=vector_field
            )
            
            return chunks
        else:
            # Legacy interface
            # Generate query embedding
            query_embedding = self.embedding_model_or_provider.embed_query(query)
            
            # Search vector store
            results = self.vector_store_or_provider.similarity_search_with_score(
                query_embedding,
                k=top_k,
                filter=filters
            )
            
            # Convert to RetrievedChunk objects
            chunks = []
            for doc, score in results:
                chunk = RetrievedChunk(
                    chunk_id=doc.metadata.get("chunk_id", ""),
                    text=doc.page_content,
                    source=doc.metadata.get("source", ""),
                    metadata=doc.metadata,
                    score=float(score) if score else None
                )
                chunks.append(chunk)
            
            return chunks
    
    def get_strategy_name(self) -> str:
        """Return strategy name."""
        return "vector_similarity"


class HybridRetrievalStrategy(RetrieverStrategy):
    """
    Hybrid retrieval combining vector and keyword search.
    Uses both semantic and lexical matching.
    
    Supports both new provider interfaces and legacy interfaces.
    """
    
    def __init__(
        self,
        vector_store_or_provider: Any,
        embedding_model_or_provider: Any,
        keyword_store_or_provider: Any = None,
        alpha: float = 0.7
    ):
        """
        Initialize hybrid retrieval strategy.
        
        Args:
            vector_store_or_provider: AIIndexProvider (new) or vector_store (legacy)
            embedding_model_or_provider: EmbeddingProvider (new) or embedding_model (legacy)
            keyword_store_or_provider: AISearchProvider (new) or keyword_store (legacy) or None
            alpha: Weight for vector search (1-alpha for keyword)
        """
        self.vector_store_or_provider = vector_store_or_provider
        self.embedding_model_or_provider = embedding_model_or_provider
        self.keyword_store_or_provider = keyword_store_or_provider
        self.alpha = alpha
        
        # Detect interface type
        from src.agents.rag.providers import AIIndexProvider, EmbeddingProvider
        self.uses_new_interface = (
            isinstance(vector_store_or_provider, AIIndexProvider) and
            isinstance(embedding_model_or_provider, EmbeddingProvider)
        )
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[RetrievedChunk]:
        """
        Retrieve chunks using hybrid approach.
        
        Args:
            query: User query
            top_k: Number of results
            filters: Metadata filters
            
        Returns:
            List of retrieved chunks
        """
        if self.uses_new_interface:
            # Use new provider interface
            ai_index_provider = self.vector_store_or_provider
            embedding_provider = self.embedding_model_or_provider
            
            # Generate query embedding
            query_embedding = embedding_provider.embed_query(query)
            
            # Get vector and text fields
            vector_fields = ai_index_provider.get_vector_fields()
            vector_field = vector_fields[0] if vector_fields else None
            text_fields = ai_index_provider.get_text_fields()
            
            # Use hybrid_search if available, otherwise combine vector and keyword
            try:
                chunks = ai_index_provider.hybrid_search(
                    query_vector=query_embedding,
                    query_text=query,
                    top_k=top_k,
                    filters=filters,
                    vector_field=vector_field,
                    text_fields=text_fields,
                    alpha=self.alpha
                )
                return chunks
            except NotImplementedError:
                # Fall back to combining vector and keyword searches
                vector_chunks = ai_index_provider.search(
                    query_vector=query_embedding,
                    top_k=top_k * 2,
                    filters=filters,
                    vector_field=vector_field
                )
                
                keyword_chunks = ai_index_provider.keyword_search(
                    query_text=query,
                    top_k=top_k * 2,
                    filters=filters,
                    text_fields=text_fields
                )
                
                return self._combine_results(vector_chunks, keyword_chunks, top_k)
        else:
            # Legacy interface
            # Vector retrieval
            vector_strategy = VectorRetrievalStrategy(
                self.vector_store_or_provider,
                self.embedding_model_or_provider
            )
            vector_chunks = vector_strategy.retrieve(query, top_k * 2, filters)
            
            # Keyword retrieval
            if self.keyword_store_or_provider:
                if hasattr(self.keyword_store_or_provider, 'search'):
                    keyword_chunks = self.keyword_store_or_provider.search(query, top_k * 2, filters)
                else:
                    keyword_chunks = []
            else:
                keyword_chunks = []
            
            # Combine and rerank
            combined_chunks = self._combine_results(
                vector_chunks,
                keyword_chunks,
                top_k
            )
            
            return combined_chunks
    
    def _combine_results(
        self,
        vector_chunks: List[RetrievedChunk],
        keyword_chunks: List[RetrievedChunk],
        top_k: int
    ) -> List[RetrievedChunk]:
        """Combine and score results from both methods."""
        chunk_scores: Dict[str, RetrievedChunk] = {}
        
        # Score vector results
        for i, chunk in enumerate(vector_chunks):
            normalized_score = 1.0 - (i / len(vector_chunks)) if vector_chunks else 0.0
            weighted_score = normalized_score * self.alpha
            
            if chunk.chunk_id in chunk_scores:
                chunk_scores[chunk.chunk_id].score = (
                    chunk_scores[chunk.chunk_id].score or 0.0
                ) + weighted_score
            else:
                chunk.score = weighted_score
                chunk_scores[chunk.chunk_id] = chunk
        
        # Score keyword results
        for i, chunk in enumerate(keyword_chunks):
            normalized_score = 1.0 - (i / len(keyword_chunks)) if keyword_chunks else 0.0
            weighted_score = normalized_score * (1 - self.alpha)
            
            if chunk.chunk_id in chunk_scores:
                chunk_scores[chunk.chunk_id].score = (
                    chunk_scores[chunk.chunk_id].score or 0.0
                ) + weighted_score
            else:
                chunk.score = weighted_score
                chunk_scores[chunk.chunk_id] = chunk
        
        # Sort by combined score and return top_k
        sorted_chunks = sorted(
            chunk_scores.values(),
            key=lambda x: x.score or 0.0,
            reverse=True
        )
        
        return sorted_chunks[:top_k]
    
    def get_strategy_name(self) -> str:
        """Return strategy name."""
        return "hybrid"


class KeywordRetrievalStrategy(RetrieverStrategy):
    """
    Keyword-based retrieval strategy (BM25, TF-IDF, etc.).
    Uses lexical matching for exact term matching.
    
    Supports both new provider interfaces and legacy interfaces.
    """
    
    def __init__(self, keyword_store_or_provider: Any):
        """
        Initialize keyword retrieval strategy.
        
        Args:
            keyword_store_or_provider: AIIndexProvider (new) or keyword_store (legacy)
        """
        self.keyword_store_or_provider = keyword_store_or_provider
        
        # Detect interface type
        from src.agents.rag.providers import AIIndexProvider
        self.uses_new_interface = isinstance(keyword_store_or_provider, AIIndexProvider)
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[RetrievedChunk]:
        """
        Retrieve chunks using keyword matching.
        
        Args:
            query: User query
            top_k: Number of results
            filters: Metadata filters
            
        Returns:
            List of retrieved chunks
        """
        if self.uses_new_interface:
            # Use new provider interface
            ai_index_provider = self.keyword_store_or_provider
            text_fields = ai_index_provider.get_text_fields()
            
            chunks = ai_index_provider.keyword_search(
                query_text=query,
                top_k=top_k,
                filters=filters,
                text_fields=text_fields
            )
            
            return chunks
        else:
            # Legacy interface
            results = self.keyword_store_or_provider.search(query, top_k, filters)
            
            # If results are already RetrievedChunk objects, return them
            if results and isinstance(results[0], RetrievedChunk):
                return results
            
            # Otherwise, convert from dict format
            chunks = []
            for result in results:
                if isinstance(result, dict):
                    chunk = RetrievedChunk(
                        chunk_id=result.get("chunk_id", ""),
                        text=result.get("text", ""),
                        source=result.get("source", ""),
                        metadata=result.get("metadata", {}),
                        score=result.get("score")
                    )
                    chunks.append(chunk)
                else:
                    chunks.append(result)
            
            return chunks
    
    def get_strategy_name(self) -> str:
        """Return strategy name."""
        return "keyword"

