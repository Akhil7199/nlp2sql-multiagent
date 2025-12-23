"""
RAG Agent Base Classes
======================

Abstract base classes following the PipelineBase pattern.
Defines contracts for all RAG agents using OOP principles.
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
from src.agents.rag.models import (
    RetrievalResult,
    AugmentationResult,
    GenerationResult,
    RetrievedChunk,
    AugmentedContext,
    GenerationConfig
)


class PipelineBase(ABC):
    """
    Abstract base class for all pipeline stages.
    Follows the Template Method pattern.
    """
    
    @abstractmethod
    def load(self, input_data: Any) -> Any:
        """
        Load and validate input data.
        
        Args:
            input_data: Input to be processed
            
        Returns:
            Validated and processed input
        """
        pass
    
    @abstractmethod
    def process(self, data: Any) -> Any:
        """
        Core processing logic.
        
        Args:
            data: Validated input data
            
        Returns:
            Processed output
        """
        pass
    
    @abstractmethod
    def save(self, output: Any) -> Any:
        """
        Save and format output.
        
        Args:
            output: Processed output
            
        Returns:
            Formatted final output
        """
        pass
    
    def execute(self, input_data: Any) -> Any:
        """
        Template method that orchestrates the pipeline.
        
        Args:
            input_data: Raw input data
            
        Returns:
            Final processed output
        """
        loaded = self.load(input_data)
        processed = self.process(loaded)
        return self.save(processed)


class RetrieverStrategy(ABC):
    """
    Strategy interface for different retrieval methods.
    Implements Strategy pattern for swappable retrieval algorithms.
    """
    
    @abstractmethod
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[RetrievedChunk]:
        """
        Retrieve relevant chunks based on query.
        
        Args:
            query: User query string
            top_k: Number of chunks to retrieve
            filters: Optional metadata filters
            
        Returns:
            List of retrieved chunks
        """
        pass
    
    @abstractmethod
    def get_strategy_name(self) -> str:
        """Return the name of this retrieval strategy."""
        pass


class AugmentationStrategy(ABC):
    """
    Strategy interface for different augmentation methods.
    Implements Strategy pattern for context enhancement.
    """
    
    @abstractmethod
    def augment(
        self,
        chunks: List[RetrievedChunk],
        query: str
    ) -> AugmentedContext:
        """
        Augment retrieved chunks with additional context.
        
        Args:
            chunks: Retrieved chunks to augment
            query: Original user query
            
        Returns:
            Augmented context
        """
        pass
    
    @abstractmethod
    def get_strategy_name(self) -> str:
        """Return the name of this augmentation strategy."""
        pass


class RerankingStrategy(ABC):
    """
    Strategy interface for different reranking methods.
    Implements Strategy pattern for result reranking.
    """
    
    @abstractmethod
    def rerank(
        self,
        chunks: List[RetrievedChunk],
        query: str,
        top_k: Optional[int] = None
    ) -> List[RetrievedChunk]:
        """
        Rerank chunks based on relevance to query.
        
        Args:
            chunks: Chunks to rerank
            query: Original user query
            top_k: Optional limit on number of chunks
            
        Returns:
            Reranked list of chunks
        """
        pass
    
    @abstractmethod
    def get_strategy_name(self) -> str:
        """Return the name of this reranking strategy."""
        pass


class RetrieverAgentBase(PipelineBase):
    """
    Abstract base class for Retriever Agent.
    Defines the contract for retrieval operations.
    """
    
    def __init__(self, strategy: RetrieverStrategy):
        """
        Initialize with a retrieval strategy.
        
        Args:
            strategy: Concrete retrieval strategy implementation
        """
        self.strategy = strategy
    
    @abstractmethod
    def load(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Load and validate retrieval input."""
        pass
    
    @abstractmethod
    def process(self, data: Dict[str, Any]) -> RetrievalResult:
        """Process retrieval request."""
        pass
    
    @abstractmethod
    def save(self, output: RetrievalResult) -> RetrievalResult:
        """Save and format retrieval result."""
        pass


class AugmentedAgentBase(PipelineBase):
    """
    Abstract base class for Augmented Agent.
    Defines the contract for context augmentation.
    """
    
    def __init__(
        self,
        augmentation_strategy: AugmentationStrategy,
        reranking_strategy: Optional[RerankingStrategy] = None
    ):
        """
        Initialize with augmentation and optional reranking strategies.
        
        Args:
            augmentation_strategy: Concrete augmentation strategy
            reranking_strategy: Optional reranking strategy
        """
        self.augmentation_strategy = augmentation_strategy
        self.reranking_strategy = reranking_strategy
    
    @abstractmethod
    def load(self, input_data: RetrievalResult) -> RetrievalResult:
        """Load and validate augmentation input."""
        pass
    
    @abstractmethod
    def process(self, data: RetrievalResult) -> AugmentationResult:
        """Process augmentation request."""
        pass
    
    @abstractmethod
    def save(self, output: AugmentationResult) -> AugmentationResult:
        """Save and format augmentation result."""
        pass


class GenerationAgentBase(PipelineBase):
    """
    Abstract base class for Generation Agent.
    Defines the contract for answer generation.
    """
    
    @abstractmethod
    def load(
        self,
        input_data: AugmentationResult,
        config: Optional[GenerationConfig] = None
    ) -> tuple[AugmentationResult, GenerationConfig]:
        """Load and validate generation input."""
        pass
    
    @abstractmethod
    def process(
        self,
        data: tuple[AugmentationResult, GenerationConfig]
    ) -> GenerationResult:
        """Process generation request."""
        pass
    
    @abstractmethod
    def save(self, output: GenerationResult) -> GenerationResult:
        """Save and format generation result."""
        pass

