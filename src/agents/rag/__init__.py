"""
RAG Agents Module
=================

Retrieval-Augmented Generation agents following OOP principles and design patterns.

Architecture:
    - Base classes define contracts (PipelineBase pattern)
    - Strategy pattern for swappable algorithms
    - Factory pattern for agent instantiation
    - Repository pattern for data access
    - Pydantic models for type safety

Agents:
    - RetrieverAgent: Retrieves relevant document chunks
    - AugmentedAgent: Augments context and reranks results
    - GenerationAgent: Generates final answers using LLM
"""

from .base import (
    PipelineBase,
    RetrieverStrategy,
    AugmentationStrategy,
    RerankingStrategy,
    RetrieverAgentBase,
    AugmentedAgentBase,
    GenerationAgentBase
)

from .models import (
    RetrievedChunk,
    RetrievalResult,
    AugmentedContext,
    AugmentationResult,
    GenerationConfig,
    GeneratedAnswer,
    GenerationResult,
    RAGPipelineState
)

from .retriever_agent import RetrieverAgent
from .augmented_agent import AugmentedAgent
from .generation_agent import GenerationAgent
from .factory import RAGAgentFactory
from .graph import RAGGraphBuilder
from .input_parser import RAGInputParser
from .response_formatter import RAGResponseFormatter
from .schemas import (
    RAGInputSchema,
    RAGOutputSchema,
    SchemaValidator
)
from .config import (
    RAGAgentConfig,
    IndexFieldConfig,
    RAGAgentSettings,
    RAGAgentBuilder,
    AIIndexConfig,
    AISearchConfig,
    LLMConfig,
    EmbeddingConfig
)
from .providers import (
    AIIndexProvider,
    AISearchProvider,
    EmbeddingProvider,
    LLMProvider
)
from .agent import RAGAgent
from .schema import (
    VectorStoreField,
    VectorStoreSchema,
    FieldType,
    AnalyzerType,
    DefaultRAGSchema
)

__all__ = [
    # Base classes
    "PipelineBase",
    "RetrieverStrategy",
    "AugmentationStrategy",
    "RerankingStrategy",
    "RetrieverAgentBase",
    "AugmentedAgentBase",
    "GenerationAgentBase",
    # Models
    "RetrievedChunk",
    "RetrievalResult",
    "AugmentedContext",
    "AugmentationResult",
    "GenerationConfig",
    "GeneratedAnswer",
    "GenerationResult",
    "RAGPipelineState",
    # Agents
    "RetrieverAgent",
    "AugmentedAgent",
    "GenerationAgent",
    # Factory
    "RAGAgentFactory",
    # Pipeline (LangGraph-based)
    "RAGGraphBuilder",
    # Input Parser
    "RAGInputParser",
    # Response Formatter
    "RAGResponseFormatter",
    # Schemas
    "RAGInputSchema",
    "RAGOutputSchema",
    "SchemaValidator",
    # Configuration
    "RAGAgentConfig",
    "IndexFieldConfig",
    "RAGAgentSettings",
    "RAGAgentBuilder",
    "AIIndexConfig",
    "AISearchConfig",
    "LLMConfig",
    "EmbeddingConfig",
    # Providers
    "AIIndexProvider",
    "AISearchProvider",
    "EmbeddingProvider",
    "LLMProvider",
    # Main Agent
    "RAGAgent",
    # Schema (Vector Store)
    "VectorStoreField",
    "VectorStoreSchema",
    "FieldType",
    "AnalyzerType",
    "DefaultRAGSchema",
]

