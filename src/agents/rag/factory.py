"""
RAG Agent Factory
=================

Factory pattern implementation for creating RAG agents.
Centralizes agent instantiation logic and configuration.
"""

from typing import Optional, Dict, Any
import logging
from src.agents.rag.retriever_agent import RetrieverAgent
from src.agents.rag.augmented_agent import AugmentedAgent
from src.agents.rag.generation_agent import GenerationAgent
from src.agents.rag.models import GenerationConfig
from src.agents.rag.base import (
    RetrieverStrategy,
    AugmentationStrategy,
    RerankingStrategy
)
from src.agents.rag.strategies import (
    VectorRetrievalStrategy,
    HybridRetrievalStrategy,
    KeywordRetrievalStrategy,
    BasicAugmentationStrategy,
    ContextExpansionStrategy,
    SimpleRerankingStrategy,
    CrossEncoderRerankingStrategy
)

logger = logging.getLogger(__name__)


class RAGAgentFactory:
    """
    Factory for creating RAG agents with proper dependencies.
    
    Implements Factory pattern to encapsulate complex object creation.
    Supports different configurations for different use cases.
    """
    
    @staticmethod
    def create_retriever_agent(
        strategy_type: str = "vector",
        ai_index_provider: Optional[Any] = None,
        embedding_provider: Optional[Any] = None,
        ai_search_provider: Optional[Any] = None,
        # Legacy parameters for backward compatibility
        vector_store: Optional[Any] = None,
        embedding_model: Optional[Any] = None,
        keyword_store: Optional[Any] = None,
        hybrid_alpha: float = 0.7,
        top_k: int = 5
    ) -> RetrieverAgent:
        """
        Create a Retriever Agent with specified strategy.
        
        Follows AI systems design with provider abstraction:
        - Uses AIIndexProvider and EmbeddingProvider interfaces
        - Supports any AI index and embedding provider
        - Maintains backward compatibility with legacy parameters
        
        Args:
            strategy_type: Type of retrieval strategy ("vector", "hybrid", "keyword")
            ai_index_provider: AIIndexProvider instance (new interface)
            embedding_provider: EmbeddingProvider instance (new interface)
            ai_search_provider: AISearchProvider instance (optional, for advanced search)
            vector_store: Legacy vector database client (for backward compatibility)
            embedding_model: Legacy embedding model (for backward compatibility)
            keyword_store: Legacy keyword search client (for backward compatibility)
            hybrid_alpha: Weight for vector search in hybrid (0-1)
            top_k: Default number of chunks to retrieve
            
        Returns:
            Configured RetrieverAgent
            
        Raises:
            ValueError: If required dependencies are missing
        """
        from src.agents.rag.providers import AIIndexProvider, EmbeddingProvider
        
        strategy: RetrieverStrategy
        
        # Use new provider interfaces if provided, otherwise fall back to legacy
        if ai_index_provider and embedding_provider:
            # New provider-based approach
            if strategy_type == "vector":
                strategy = VectorRetrievalStrategy(ai_index_provider, embedding_provider)
            elif strategy_type == "hybrid":
                strategy = HybridRetrievalStrategy(
                    ai_index_provider,
                    embedding_provider,
                    ai_search_provider,
                    hybrid_alpha
                )
            elif strategy_type == "keyword":
                if not ai_index_provider:
                    raise ValueError("ai_index_provider required for keyword strategy")
                strategy = KeywordRetrievalStrategy(ai_index_provider)
            else:
                raise ValueError(f"Unknown strategy type: {strategy_type}")
        else:
            # Legacy approach (backward compatibility)
            if strategy_type == "vector":
                if not vector_store or not embedding_model:
                    raise ValueError("vector_store and embedding_model required for vector strategy")
                strategy = VectorRetrievalStrategy(vector_store, embedding_model)
            elif strategy_type == "hybrid":
                if not vector_store or not embedding_model or not keyword_store:
                    raise ValueError(
                        "vector_store, embedding_model, and keyword_store required for hybrid strategy"
                    )
                strategy = HybridRetrievalStrategy(
                    vector_store,
                    embedding_model,
                    keyword_store,
                    hybrid_alpha
                )
            elif strategy_type == "keyword":
                if not keyword_store:
                    raise ValueError("keyword_store required for keyword strategy")
                strategy = KeywordRetrievalStrategy(keyword_store)
            else:
                raise ValueError(f"Unknown strategy type: {strategy_type}")
        
        logger.info(f"Created RetrieverAgent with {strategy_type} strategy")
        return RetrieverAgent(strategy, default_top_k=top_k)
    
    @staticmethod
    def create_augmented_agent(
        augmentation_type: str = "basic",
        reranking_type: Optional[str] = None,
        ai_index_provider: Optional[Any] = None,
        # Legacy parameter for backward compatibility
        vector_store: Optional[Any] = None,
        expansion_factor: float = 1.5,
        cross_encoder_model: Optional[Any] = None
    ) -> AugmentedAgent:
        """
        Create an Augmented Agent with specified strategies.
        
        Follows AI systems design with provider abstraction:
        - Uses AIIndexProvider interface
        - Supports any AI index provider
        - Maintains backward compatibility with legacy parameters
        
        Args:
            augmentation_type: Type of augmentation ("basic", "context_expansion")
            reranking_type: Type of reranking ("simple", "cross_encoder", None)
            ai_index_provider: AIIndexProvider instance (new interface)
            vector_store: Legacy vector database (for backward compatibility)
            expansion_factor: Multiplier for context expansion
            cross_encoder_model: Cross-encoder model for reranking
            
        Returns:
            Configured AugmentedAgent
            
        Raises:
            ValueError: If required dependencies are missing
        """
        augmentation_strategy: AugmentationStrategy
        
        if augmentation_type == "basic":
            augmentation_strategy = BasicAugmentationStrategy()
            
        elif augmentation_type == "context_expansion":
            # Use new provider interface if provided, otherwise legacy
            provider = ai_index_provider or vector_store
            if not provider:
                raise ValueError("ai_index_provider or vector_store required for context_expansion")
            augmentation_strategy = ContextExpansionStrategy(
                provider,
                expansion_factor
            )
            
        else:
            raise ValueError(f"Unknown augmentation type: {augmentation_type}")
        
        reranking_strategy: Optional[RerankingStrategy] = None
        
        if reranking_type == "simple":
            reranking_strategy = SimpleRerankingStrategy()
            
        elif reranking_type == "cross_encoder":
            if not cross_encoder_model:
                raise ValueError("cross_encoder_model required for cross_encoder reranking")
            reranking_strategy = CrossEncoderRerankingStrategy(cross_encoder_model)
        
        logger.info(
            f"Created AugmentedAgent with {augmentation_type} augmentation "
            f"and {reranking_type or 'no'} reranking"
        )
        return AugmentedAgent(augmentation_strategy, reranking_strategy)
    
    @staticmethod
    def create_generation_agent(
        llm_provider: Optional[Any] = None,
        config: Optional[GenerationConfig] = None,
        system_prompt_template: Optional[str] = None,
        # Legacy parameter for backward compatibility
        llm_client: Optional[Any] = None
    ) -> GenerationAgent:
        """
        Create a Generation Agent.
        
        Follows AI systems design with provider abstraction:
        - Uses LLMProvider interface
        - Supports any LLM provider
        - Maintains backward compatibility with legacy parameters
        
        Args:
            llm_provider: LLMProvider instance (new interface)
            config: Generation configuration
            system_prompt_template: Custom system prompt template
            llm_client: Legacy LLM client (for backward compatibility)
            
        Returns:
            Configured GenerationAgent
            
        Raises:
            ValueError: If llm_provider or llm_client is not provided
        """
        # Use new provider interface if provided, otherwise legacy
        provider = llm_provider or llm_client
        if not provider:
            raise ValueError("llm_provider or llm_client is required")
        
        logger.info("Created GenerationAgent")
        return GenerationAgent(
            llm_provider=provider,
            default_config=config,
            system_prompt_template=system_prompt_template
        )
    
