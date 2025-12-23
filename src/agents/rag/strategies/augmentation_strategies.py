"""
Augmentation Strategies
=======================

Concrete implementations of augmentation strategies for context enhancement.
"""

from typing import List, Any
from src.agents.rag.base import AugmentationStrategy
from src.agents.rag.models import RetrievedChunk, AugmentedContext


class BasicAugmentationStrategy(AugmentationStrategy):
    """
    Basic augmentation that simply passes through chunks.
    No additional context expansion.
    """
    
    def augment(
        self,
        chunks: List[RetrievedChunk],
        query: str
    ) -> AugmentedContext:
        """
        Basic augmentation - no changes to chunks.
        
        Args:
            chunks: Retrieved chunks
            query: Original query
            
        Returns:
            Augmented context with original chunks
        """
        return AugmentedContext(
            original_chunks=chunks,
            augmented_chunks=chunks,
            reranked_chunks=chunks,
            augmentation_strategy=self.get_strategy_name()
        )
    
    def get_strategy_name(self) -> str:
        """Return strategy name."""
        return "basic"


class ContextExpansionStrategy(AugmentationStrategy):
    """
    Context expansion strategy that adds related chunks.
    Expands context by finding related documents.
    """
    
    def __init__(self, vector_store: Any, expansion_factor: float = 1.5):
        """
        Initialize context expansion strategy.
        
        Args:
            vector_store: Vector database for finding related chunks
            expansion_factor: Multiplier for number of chunks to retrieve
        """
        self.vector_store = vector_store
        self.expansion_factor = expansion_factor
    
    def augment(
        self,
        chunks: List[RetrievedChunk],
        query: str
    ) -> AugmentedContext:
        """
        Expand context by finding related chunks.
        
        Args:
            chunks: Retrieved chunks
            query: Original query
            
        Returns:
            Augmented context with expanded chunks
        """
        # Get embeddings from original chunks
        expanded_chunks = chunks.copy()
        
        # For each chunk, find related chunks
        for chunk in chunks[:3]:  # Limit to top 3 to avoid explosion
            if chunk.embedding:
                related = self.vector_store.similarity_search_by_vector(
                    chunk.embedding,
                    k=int(len(chunks) * self.expansion_factor)
                )
                
                # Add related chunks that aren't already included
                existing_ids = {c.chunk_id for c in expanded_chunks}
                for related_chunk in related:
                    if related_chunk.chunk_id not in existing_ids:
                        expanded_chunks.append(related_chunk)
        
        # Remove duplicates and limit
        seen_ids = set()
        unique_chunks = []
        for chunk in expanded_chunks:
            if chunk.chunk_id not in seen_ids:
                seen_ids.add(chunk.chunk_id)
                unique_chunks.append(chunk)
        
        return AugmentedContext(
            original_chunks=chunks,
            augmented_chunks=unique_chunks,
            reranked_chunks=unique_chunks,
            augmentation_strategy=self.get_strategy_name()
        )
    
    def get_strategy_name(self) -> str:
        """Return strategy name."""
        return "context_expansion"

