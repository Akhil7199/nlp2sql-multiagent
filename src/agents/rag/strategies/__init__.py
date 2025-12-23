"""
Retrieval and Augmentation Strategies
=====================================

Concrete implementations of Strategy pattern for RAG operations.
"""

from .retrieval_strategies import (
    VectorRetrievalStrategy,
    HybridRetrievalStrategy,
    KeywordRetrievalStrategy
)
from .augmentation_strategies import (
    BasicAugmentationStrategy,
    ContextExpansionStrategy
)
from .reranking_strategies import (
    SimpleRerankingStrategy,
    CrossEncoderRerankingStrategy
)

__all__ = [
    "VectorRetrievalStrategy",
    "HybridRetrievalStrategy",
    "KeywordRetrievalStrategy",
    "BasicAugmentationStrategy",
    "ContextExpansionStrategy",
    "SimpleRerankingStrategy",
    "CrossEncoderRerankingStrategy",
]

