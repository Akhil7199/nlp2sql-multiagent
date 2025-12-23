"""
Reranking Strategies
====================

Concrete implementations of reranking strategies for result refinement.
"""

from typing import List, Optional, Any
from src.agents.rag.base import RerankingStrategy
from src.agents.rag.models import RetrievedChunk


class SimpleRerankingStrategy(RerankingStrategy):
    """
    Simple reranking based on existing scores.
    Sorts by score in descending order.
    """
    
    def rerank(
        self,
        chunks: List[RetrievedChunk],
        query: str,
        top_k: Optional[int] = None
    ) -> List[RetrievedChunk]:
        """
        Rerank chunks by score.
        
        Args:
            chunks: Chunks to rerank
            query: Original query (unused in simple strategy)
            top_k: Optional limit
            
        Returns:
            Reranked chunks
        """
        # Sort by score descending
        sorted_chunks = sorted(
            chunks,
            key=lambda x: x.score or 0.0,
            reverse=True
        )
        
        if top_k:
            return sorted_chunks[:top_k]
        
        return sorted_chunks
    
    def get_strategy_name(self) -> str:
        """Return strategy name."""
        return "simple_score"


class CrossEncoderRerankingStrategy(RerankingStrategy):
    """
    Cross-encoder reranking using a cross-encoder model.
    More accurate but slower than bi-encoder approaches.
    """
    
    def __init__(self, cross_encoder_model: Any):
        """
        Initialize cross-encoder reranking strategy.
        
        Args:
            cross_encoder_model: Cross-encoder model for reranking
        """
        self.cross_encoder_model = cross_encoder_model
    
    def rerank(
        self,
        chunks: List[RetrievedChunk],
        query: str,
        top_k: Optional[int] = None
    ) -> List[RetrievedChunk]:
        """
        Rerank chunks using cross-encoder.
        
        Args:
            chunks: Chunks to rerank
            query: Original query
            top_k: Optional limit
            
        Returns:
            Reranked chunks
        """
        if not chunks:
            return []
        
        # Prepare pairs for cross-encoder
        pairs = [(query, chunk.text) for chunk in chunks]
        
        # Get relevance scores
        scores = self.cross_encoder_model.predict(pairs)
        
        # Update chunk scores and sort
        for chunk, score in zip(chunks, scores):
            chunk.score = float(score)
        
        sorted_chunks = sorted(
            chunks,
            key=lambda x: x.score or 0.0,
            reverse=True
        )
        
        if top_k:
            return sorted_chunks[:top_k]
        
        return sorted_chunks
    
    def get_strategy_name(self) -> str:
        """Return strategy name."""
        return "cross_encoder"

