"""
Augmented Agent
===============

Augments retrieved context with additional information and reranks results.
Implements the AugmentedAgentBase using Strategy pattern.
"""

from typing import Optional
import logging
from src.agents.rag.base import (
    AugmentedAgentBase,
    AugmentationStrategy,
    RerankingStrategy
)
from src.agents.rag.models import RetrievalResult, AugmentationResult
from src.agents.enums import AgentStatus

logger = logging.getLogger(__name__)


class AugmentedAgent(AugmentedAgentBase):
    """
    Concrete implementation of Augmented Agent.
    
    Enhances retrieved chunks through:
    - Context augmentation (expanding related information)
    - Reranking (improving relevance ordering)
    """
    
    def __init__(
        self,
        augmentation_strategy: AugmentationStrategy,
        reranking_strategy: Optional[RerankingStrategy] = None
    ):
        """
        Initialize Augmented Agent.
        
        Args:
            augmentation_strategy: Strategy for context augmentation
            reranking_strategy: Optional strategy for reranking
        """
        super().__init__(augmentation_strategy, reranking_strategy)
        logger.info(
            f"AugmentedAgent initialized with augmentation: "
            f"{augmentation_strategy.get_strategy_name()}, "
            f"reranking: {reranking_strategy.get_strategy_name() if reranking_strategy else 'none'}"
        )
    
    def load(self, input_data: RetrievalResult) -> RetrievalResult:
        """
        Load and validate augmentation input.
        
        Args:
            input_data: RetrievalResult from Retriever Agent
            
        Returns:
            Validated RetrievalResult
            
        Raises:
            ValueError: If input is invalid
        """
        if not isinstance(input_data, RetrievalResult):
            raise ValueError("Input must be a RetrievalResult")
        
        if input_data.status != AgentStatus.SUCCESS:
            raise ValueError(
                f"Cannot augment failed retrieval. Status: {input_data.status}"
            )
        
        if not input_data.chunks:
            logger.warning("No chunks to augment")
            return input_data
        
        logger.debug(
            f"Loaded augmentation input: {len(input_data.chunks)} chunks"
        )
        return input_data
    
    def process(self, data: RetrievalResult) -> AugmentationResult:
        """
        Process augmentation request.
        
        Args:
            data: Validated RetrievalResult
            
        Returns:
            AugmentationResult with augmented context
        """
        try:
            query = data.query
            chunks = data.chunks
            
            logger.info(f"Augmenting {len(chunks)} chunks for query: '{query[:50]}...'")
            
            # Apply augmentation strategy
            augmented_context = self.augmentation_strategy.augment(
                chunks=chunks,
                query=query
            )
            
            # Apply reranking if strategy is provided
            if self.reranking_strategy:
                logger.info("Applying reranking strategy")
                reranked_chunks = self.reranking_strategy.rerank(
                    chunks=augmented_context.augmented_chunks,
                    query=query
                )
                augmented_context.reranked_chunks = reranked_chunks
            else:
                # Use augmented chunks as reranked if no reranking strategy
                augmented_context.reranked_chunks = augmented_context.augmented_chunks
            
            # Generate context summary
            augmented_context.context_summary = self._generate_summary(
                augmented_context.reranked_chunks
            )
            
            result = AugmentationResult(
                status=AgentStatus.SUCCESS,
                context=augmented_context,
                reasoning=(
                    f"Augmented {len(chunks)} chunks to {len(augmented_context.augmented_chunks)} chunks. "
                    f"Reranked to {len(augmented_context.reranked_chunks)} chunks using "
                    f"{self.augmentation_strategy.get_strategy_name()}"
                )
            )
            
            logger.info(
                f"Augmentation completed: {len(augmented_context.reranked_chunks)} final chunks"
            )
            
            return result
            
        except Exception as e:
            logger.error(f"Error during augmentation: {str(e)}", exc_info=True)
            # Return minimal result on error
            from src.agents.rag.models import AugmentedContext
            return AugmentationResult(
                status=AgentStatus.FAILURE,
                context=AugmentedContext(
                    original_chunks=data.chunks,
                    augmented_chunks=data.chunks,
                    reranked_chunks=data.chunks,
                    augmentation_strategy=self.augmentation_strategy.get_strategy_name()
                ),
                reasoning=f"Augmentation failed: {str(e)}"
            )
    
    def save(self, output: AugmentationResult) -> AugmentationResult:
        """
        Save and format augmentation result.
        
        Args:
            output: AugmentationResult to format
            
        Returns:
            Formatted AugmentationResult
        """
        if output.status == AgentStatus.SUCCESS:
            logger.info(
                f"Augmentation completed: "
                f"{len(output.context.reranked_chunks)} chunks ready for generation"
            )
        else:
            logger.warning(f"Augmentation failed: {output.reasoning}")
        
        return output
    
    def _generate_summary(self, chunks: list) -> str:
        """
        Generate a brief summary of the context.
        
        Args:
            chunks: List of chunks to summarize
            
        Returns:
            Summary string
        """
        if not chunks:
            return "No context available"
        
        total_chars = sum(len(chunk.text) for chunk in chunks)
        sources = set(chunk.source for chunk in chunks)
        
        return (
            f"{len(chunks)} chunks from {len(sources)} sources "
            f"({total_chars} characters total)"
        )
    
    def augment(self, retrieval_result: RetrievalResult) -> AugmentationResult:
        """
        Convenience method for direct augmentation.
        
        Args:
            retrieval_result: RetrievalResult from Retriever Agent
            
        Returns:
            AugmentationResult
        """
        return self.execute(retrieval_result)

