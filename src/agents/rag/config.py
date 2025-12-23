"""
RAG Agent Configuration
=======================

Configuration management for RAG agents with support for:
- System prompts
- Index fields
- Environment variables (LLM, AI index endpoint, keys, embedding model)
- Provider-agnostic configuration for any AI index and AI search

Follows AI systems design principles:
- Dependency Injection: Providers injected via configuration
- Strategy Pattern: Swappable providers
- Configuration as Code: All required configurations explicitly defined
"""

from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings
from src.agents.rag.schema import VectorStoreSchema
from src.agents.rag.providers import (
    AIIndexProvider,
    AISearchProvider,
    EmbeddingProvider,
    LLMProvider
)


class AIIndexConfig(BaseModel):
    """
    Configuration for AI Index provider.
    Supports any AI index provider (Azure Cognitive Search, Pinecone, Weaviate, Qdrant, etc.)
    """
    provider_type: str = Field(..., description="AI Index provider type (azure, pinecone, weaviate, qdrant, etc.)")
    endpoint: str = Field(..., description="AI Index endpoint URL")
    api_key: str = Field(..., description="AI Index API key")
    index_name: str = Field(..., description="AI Index name")
    # Provider-specific additional configuration
    additional_config: Dict[str, Any] = Field(default_factory=dict, description="Provider-specific configuration")


class AISearchConfig(BaseModel):
    """
    Configuration for AI Search provider.
    Supports any AI search provider for semantic and hybrid search.
    """
    provider_type: str = Field(..., description="AI Search provider type")
    endpoint: Optional[str] = Field(None, description="AI Search endpoint URL (if applicable)")
    api_key: Optional[str] = Field(None, description="AI Search API key (if applicable)")
    # Provider-specific additional configuration
    additional_config: Dict[str, Any] = Field(default_factory=dict, description="Provider-specific configuration")


class LLMConfig(BaseModel):
    """
    Configuration for LLM provider.
    Supports any LLM provider (OpenAI, Azure OpenAI, Anthropic, etc.)
    """
    provider_type: str = Field(..., description="LLM provider type (openai, azure, anthropic, etc.)")
    api_key: str = Field(..., description="LLM API key")
    model: str = Field(..., description="LLM model name")
    endpoint: Optional[str] = Field(None, description="LLM endpoint URL (for Azure, etc.)")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0, description="LLM temperature")
    max_tokens: int = Field(default=2000, gt=0, description="LLM max tokens")
    # Provider-specific additional configuration
    additional_config: Dict[str, Any] = Field(default_factory=dict, description="Provider-specific configuration")


class EmbeddingConfig(BaseModel):
    """
    Configuration for Embedding provider.
    Supports any embedding provider (OpenAI, Azure OpenAI, Cohere, HuggingFace, etc.)
    """
    provider_type: str = Field(..., description="Embedding provider type (openai, azure, cohere, etc.)")
    api_key: str = Field(..., description="Embedding API key")
    model: str = Field(..., description="Embedding model name")
    endpoint: Optional[str] = Field(None, description="Embedding endpoint URL (for Azure, etc.)")
    dimension: int = Field(..., gt=0, description="Embedding dimension")
    # Provider-specific additional configuration
    additional_config: Dict[str, Any] = Field(default_factory=dict, description="Provider-specific configuration")


class RAGAgentConfig(BaseSettings):
    """
    Configuration for RAG Agent loaded from environment variables.
    
    This configuration is provider-agnostic and supports any AI index and AI search.
    All required configurations must be provided.
    """
    
    # AI Index Configuration (REQUIRED)
    ai_index_provider_type: str = Field(default="", description="AI Index provider type (azure, pinecone, weaviate, qdrant, etc.)")
    ai_index_endpoint: str = Field(default="", description="AI Index endpoint URL")
    ai_index_key: str = Field(default="", description="AI Index API key")
    ai_index_name: str = Field(default="", description="AI Index name")
    
    # AI Search Configuration (OPTIONAL - for advanced semantic search)
    ai_search_provider_type: Optional[str] = Field(default=None, description="AI Search provider type (optional)")
    ai_search_endpoint: Optional[str] = Field(default=None, description="AI Search endpoint URL (optional)")
    ai_search_key: Optional[str] = Field(default=None, description="AI Search API key (optional)")
    
    # LLM Configuration (REQUIRED)
    llm_provider_type: str = Field(default="", description="LLM provider type (openai, azure, anthropic, etc.)")
    llm_api_key: str = Field(default="", description="LLM API key")
    llm_model: str = Field(default="", description="LLM model name")
    llm_endpoint: Optional[str] = Field(default=None, description="LLM endpoint URL (for Azure, etc.)")
    llm_temperature: float = Field(default=0.7, ge=0.0, le=2.0, description="LLM temperature")
    llm_max_tokens: int = Field(default=2000, gt=0, description="LLM max tokens")
    
    # Embedding Configuration (REQUIRED)
    embedding_provider_type: str = Field(default="", description="Embedding provider type (openai, azure, cohere, etc.)")
    embedding_api_key: str = Field(default="", description="Embedding API key")
    embedding_model: str = Field(default="", description="Embedding model name")
    embedding_endpoint: Optional[str] = Field(default=None, description="Embedding endpoint URL (for Azure, etc.)")
    embedding_dimension: int = Field(default=0, gt=0, description="Embedding dimension")
    
    @model_validator(mode='after')
    def validate_required_configs(self):
        """Validate that all required configurations are provided."""
        errors = []
        
        # Validate AI Index config
        if not self.ai_index_provider_type:
            errors.append("ai_index_provider_type is required")
        if not self.ai_index_endpoint:
            errors.append("ai_index_endpoint is required")
        if not self.ai_index_key:
            errors.append("ai_index_key is required")
        if not self.ai_index_name:
            errors.append("ai_index_name is required")
        
        # Validate LLM config
        if not self.llm_provider_type:
            errors.append("llm_provider_type is required")
        if not self.llm_api_key:
            errors.append("llm_api_key is required")
        if not self.llm_model:
            errors.append("llm_model is required")
        
        # Validate Embedding config
        if not self.embedding_provider_type:
            errors.append("embedding_provider_type is required")
        if not self.embedding_api_key:
            errors.append("embedding_api_key is required")
        if not self.embedding_model:
            errors.append("embedding_model is required")
        if not self.embedding_dimension or self.embedding_dimension <= 0:
            errors.append("embedding_dimension must be > 0")
        
        if errors:
            raise ValueError(f"Missing required configurations: {', '.join(errors)}")
        
        return self
    
    def get_ai_index_config(self) -> AIIndexConfig:
        """Get AI Index configuration as AIIndexConfig object."""
        return AIIndexConfig(
            provider_type=self.ai_index_provider_type,
            endpoint=self.ai_index_endpoint,
            api_key=self.ai_index_key,
            index_name=self.ai_index_name
        )
    
    def get_ai_search_config(self) -> Optional[AISearchConfig]:
        """Get AI Search configuration as AISearchConfig object (if provided)."""
        if not self.ai_search_provider_type:
            return None
        return AISearchConfig(
            provider_type=self.ai_search_provider_type,
            endpoint=self.ai_search_endpoint,
            api_key=self.ai_search_key
        )
    
    def get_llm_config(self) -> LLMConfig:
        """Get LLM configuration as LLMConfig object."""
        return LLMConfig(
            provider_type=self.llm_provider_type,
            api_key=self.llm_api_key,
            model=self.llm_model,
            endpoint=self.llm_endpoint,
            temperature=self.llm_temperature,
            max_tokens=self.llm_max_tokens
        )
    
    def get_embedding_config(self) -> EmbeddingConfig:
        """Get Embedding configuration as EmbeddingConfig object."""
        return EmbeddingConfig(
            provider_type=self.embedding_provider_type,
            api_key=self.embedding_api_key,
            model=self.embedding_model,
            endpoint=self.embedding_endpoint,
            dimension=self.embedding_dimension
        )
    
    class Config:
        env_file = ".env"
        env_prefix = "RAG_"
        case_sensitive = False
        extra = "ignore"


class IndexFieldConfig(BaseModel):
    """
    Configuration for index fields.
    """
    field_name: str = Field(..., description="Field name in the index")
    field_type: str = Field(..., description="Field type (String, SingleCollection, etc.)")
    is_key: bool = Field(False, description="Whether this is the key field")
    retrievable: bool = Field(True, description="Whether field is retrievable")
    filterable: bool = Field(False, description="Whether field is filterable")
    sortable: bool = Field(False, description="Whether field is sortable")
    searchable: bool = Field(False, description="Whether field is searchable")
    analyzer: Optional[str] = Field(None, description="Text analyzer for searchable fields")
    dimension: Optional[int] = Field(None, description="Vector dimension (for vector fields)")


class RAGAgentSettings(BaseModel):
    """
    Complete settings for a RAG agent instance.
    
    Follows AI systems design principles:
    - Dependency Injection: Providers can be injected directly or created from config
    - Configuration as Code: All required configurations explicitly defined
    - Flexibility: Works with any AI index and AI search provider
    """
    # System prompt (REQUIRED)
    system_prompt: str = Field(..., description="System prompt for the LLM")
    
    # Index fields configuration (REQUIRED)
    index_fields: List[IndexFieldConfig] = Field(..., description="Index field configurations - defines all AI fields")
    
    # Index name (REQUIRED)
    index_name: str = Field(..., description="Name of the index")
    
    # Provider configurations (can be injected directly or created from env_config)
    # Using Any type to allow provider injection without Pydantic serialization issues
    ai_index_provider: Optional[Any] = Field(default=None, description="AI Index provider instance (injected)")
    ai_search_provider: Optional[Any] = Field(default=None, description="AI Search provider instance (optional, injected)")
    embedding_provider: Optional[Any] = Field(default=None, description="Embedding provider instance (injected)")
    llm_provider: Optional[Any] = Field(default=None, description="LLM provider instance (injected)")
    
    # Environment config (alternative to direct provider injection)
    env_config: Optional[RAGAgentConfig] = Field(default=None, description="Environment configuration (used if providers not injected)")
    
    class Config:
        arbitrary_types_allowed = True
    
    # Retrieval configuration
    retrieval_strategy: str = Field(default="vector", description="Retrieval strategy (vector, hybrid, keyword)")
    top_k: int = Field(default=5, ge=1, le=50, description="Number of chunks to retrieve")
    
    # Augmentation configuration
    augmentation_type: str = Field(default="basic", description="Augmentation type (basic, context_expansion)")
    reranking_type: Optional[str] = Field(default="simple", description="Reranking type (simple, cross_encoder)")
    
    # Generation configuration
    temperature: float = Field(default=0.7, ge=0.0, le=2.0, description="Generation temperature")
    max_tokens: int = Field(default=2000, gt=0, description="Maximum tokens in response")
    include_citations: bool = Field(default=True, description="Whether to include citations")
    
    @model_validator(mode='after')
    def validate_providers(self):
        """
        Validate that either providers are injected OR env_config is provided.
        This ensures all required dependencies are available.
        """
        has_providers = (
            self.ai_index_provider is not None and
            self.embedding_provider is not None and
            self.llm_provider is not None
        )
        has_env_config = self.env_config is not None
        
        if not has_providers and not has_env_config:
            raise ValueError(
                "Either providers must be injected (ai_index_provider, embedding_provider, llm_provider) "
                "OR env_config must be provided"
            )
        
        return self
    
    @field_validator('index_fields')
    @classmethod
    def validate_index_fields(cls, v: List[IndexFieldConfig]) -> List[IndexFieldConfig]:
        """Validate that at least one field is defined."""
        if not v:
            raise ValueError("At least one index field must be defined")
        
        # Check for key field
        key_fields = [f for f in v if f.is_key]
        if not key_fields:
            raise ValueError("At least one field must be marked as key field")
        
        # Check for vector field
        vector_fields = [f for f in v if f.field_type == "SingleCollection"]
        if not vector_fields:
            raise ValueError("At least one vector field (SingleCollection) must be defined")
        
        return v
    
    def get_vector_store_schema(self) -> VectorStoreSchema:
        """
        Convert index fields to VectorStoreSchema.
        
        Returns:
            VectorStoreSchema instance
        """
        from src.agents.rag.schema import VectorStoreField, FieldType, AnalyzerType
        
        fields = []
        for field_config in self.index_fields:
            field_type = FieldType(field_config.field_type)
            analyzer = AnalyzerType(field_config.analyzer) if field_config.analyzer else None
            
            field = VectorStoreField(
                field_name=field_config.field_name,
                field_type=field_type,
                is_key=field_config.is_key,
                retrievable=field_config.retrievable,
                filterable=field_config.filterable,
                sortable=field_config.sortable,
                facetable=False,  # Not in IndexFieldConfig
                searchable=field_config.searchable,
                analyzer=analyzer,
                dimension=field_config.dimension
            )
            fields.append(field)
        
        return VectorStoreSchema(fields=fields, index_name=self.index_name)


class RAGAgentBuilder:
    """
    Builder for creating configured RAG agents.
    
    Follows AI systems design principles:
    - Dependency Injection: Uses injected providers or creates from config
    - Factory Pattern: Creates agents with proper dependencies
    - Provider Abstraction: Works with any AI index and AI search provider
    """
    
    @staticmethod
    def create_from_settings(settings: RAGAgentSettings) -> Any:
        """
        Create a RAG agent from settings.
        
        This method follows dependency injection principles:
        1. If providers are injected, use them directly
        2. If env_config is provided, create providers from config
        3. All required configurations must be present
        
        Args:
            settings: RAGAgentSettings configuration
            
        Returns:
            RAGGraphBuilder instance
            
        Raises:
            ValueError: If required providers or configurations are missing
        """
        from src.agents.rag.factory import RAGAgentFactory
        from src.agents.rag.graph import RAGGraphBuilder
        from src.agents.rag.models import GenerationConfig
        
        # Get or create providers (Dependency Injection)
        ai_index_provider = settings.ai_index_provider
        embedding_provider = settings.embedding_provider
        llm_provider = settings.llm_provider
        ai_search_provider = settings.ai_search_provider
        
        # If providers not injected, create from env_config
        if not ai_index_provider or not embedding_provider or not llm_provider:
            if not settings.env_config:
                raise ValueError("Either providers must be injected or env_config must be provided")
            
            env_config = settings.env_config
            
            # Create AI Index provider
            if not ai_index_provider:
                ai_index_provider = RAGAgentBuilder._create_ai_index_provider(
                    env_config.get_ai_index_config(),
                    settings.index_name
                )
            
            # Create Embedding provider
            if not embedding_provider:
                embedding_provider = RAGAgentBuilder._create_embedding_provider(
                    env_config.get_embedding_config()
                )
            
            # Create LLM provider
            if not llm_provider:
                llm_provider = RAGAgentBuilder._create_llm_provider(
                    env_config.get_llm_config()
                )
            
            # AI Search provider is optional and not yet implemented
            # Keep ai_search_provider as None if not injected
        
        # Create retriever agent (uses AI Index provider)
        retriever = RAGAgentFactory.create_retriever_agent(
            strategy_type=settings.retrieval_strategy,
            ai_index_provider=ai_index_provider,
            embedding_provider=embedding_provider,
            ai_search_provider=ai_search_provider,
            top_k=settings.top_k
        )
        
        # Create augmented agent (uses AI Index provider)
        augmented = RAGAgentFactory.create_augmented_agent(
            augmentation_type=settings.augmentation_type,
            reranking_type=settings.reranking_type,
            ai_index_provider=ai_index_provider
        )
        
        # Create generation agent (uses LLM provider)
        generation_config = GenerationConfig(
            temperature=settings.temperature,
            max_tokens=settings.max_tokens,
            include_citations=settings.include_citations,
            system_prompt=settings.system_prompt
        )
        
        generation = RAGAgentFactory.create_generation_agent(
            llm_provider=llm_provider,
            config=generation_config,
            system_prompt_template=settings.system_prompt
        )
        
        # Create and return RAG graph builder
        return RAGGraphBuilder(
            retriever_agent=retriever,
            augmented_agent=augmented,
            generation_agent=generation
        )
    
    @staticmethod
    def _create_ai_index_provider(config: AIIndexConfig, index_name: str) -> AIIndexProvider:
        """
        Create AI Index provider based on configuration.
        Supports any AI index provider (Azure, Pinecone, Weaviate, Qdrant, etc.)
        
        Args:
            config: AI Index configuration
            index_name: Index name (may override config.index_name)
            
        Returns:
            AIIndexProvider instance
            
        Raises:
            ValueError: If provider type is unsupported
        """
        provider_type = config.provider_type.lower()
        
        if provider_type == "azure":
            from src.agents.rag.providers_impl import AzureAIIndexProvider
            
            return AzureAIIndexProvider(
                endpoint=config.endpoint,
                api_key=config.api_key,
                index_name=index_name or config.index_name,
                additional_config=config.additional_config
            )
        elif provider_type == "pinecone":
            from src.agents.rag.providers_impl import PineconeAIIndexProvider
            
            return PineconeAIIndexProvider(
                api_key=config.api_key,
                index_name=index_name or config.index_name,
                additional_config=config.additional_config
            )
        elif provider_type == "weaviate":
            from src.agents.rag.providers_impl import WeaviateAIIndexProvider
            
            return WeaviateAIIndexProvider(
                endpoint=config.endpoint,
                api_key=config.api_key,
                index_name=index_name or config.index_name,
                additional_config=config.additional_config
            )
        elif provider_type == "qdrant":
            from src.agents.rag.providers_impl import QdrantAIIndexProvider
            
            return QdrantAIIndexProvider(
                endpoint=config.endpoint,
                api_key=config.api_key,
                index_name=index_name or config.index_name,
                additional_config=config.additional_config
            )
        else:
            raise ValueError(
                f"Unsupported AI Index provider type: {provider_type}. "
                f"Supported types: azure, pinecone, weaviate, qdrant"
            )
    
    @staticmethod
    def _create_embedding_provider(config: EmbeddingConfig) -> EmbeddingProvider:
        """
        Create Embedding provider based on configuration.
        Supports any embedding provider (OpenAI, Azure, Cohere, HuggingFace, etc.)
        
        Args:
            config: Embedding configuration
            
        Returns:
            EmbeddingProvider instance
            
        Raises:
            ValueError: If provider type is unsupported
        """
        provider_type = config.provider_type.lower()
        
        if provider_type == "openai":
            from src.agents.rag.providers_impl import OpenAIEmbeddingProvider
            
            return OpenAIEmbeddingProvider(
                api_key=config.api_key,
                model=config.model,
                dimension=config.dimension,
                additional_config=config.additional_config
            )
        elif provider_type == "azure":
            from src.agents.rag.providers_impl import AzureEmbeddingProvider
            
            return AzureEmbeddingProvider(
                api_key=config.api_key,
                endpoint=config.endpoint,
                model=config.model,
                dimension=config.dimension,
                additional_config=config.additional_config
            )
        elif provider_type == "cohere":
            from src.agents.rag.providers_impl import CohereEmbeddingProvider
            
            return CohereEmbeddingProvider(
                api_key=config.api_key,
                model=config.model,
                dimension=config.dimension,
                additional_config=config.additional_config
            )
        else:
            raise ValueError(
                f"Unsupported Embedding provider type: {provider_type}. "
                f"Supported types: openai, azure, cohere"
            )
    
    @staticmethod
    def _create_llm_provider(config: LLMConfig) -> LLMProvider:
        """
        Create LLM provider based on configuration.
        Supports any LLM provider (OpenAI, Azure OpenAI, Anthropic, etc.)
        
        Args:
            config: LLM configuration
            
        Returns:
            LLMProvider instance
            
        Raises:
            ValueError: If provider type is unsupported
        """
        provider_type = config.provider_type.lower()
        
        if provider_type == "openai":
            from src.agents.rag.providers_impl import OpenAILLMProvider
            
            return OpenAILLMProvider(
                api_key=config.api_key,
                model=config.model,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                additional_config=config.additional_config
            )
        elif provider_type == "azure":
            from src.agents.rag.providers_impl import AzureLLMProvider
            
            return AzureLLMProvider(
                api_key=config.api_key,
                endpoint=config.endpoint,
                model=config.model,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                additional_config=config.additional_config
            )
        elif provider_type == "anthropic":
            from src.agents.rag.providers_impl import AnthropicLLMProvider
            
            return AnthropicLLMProvider(
                api_key=config.api_key,
                model=config.model,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                additional_config=config.additional_config
            )
        else:
            raise ValueError(
                f"Unsupported LLM provider type: {provider_type}. "
                f"Supported types: openai, azure, anthropic"
            )
    

