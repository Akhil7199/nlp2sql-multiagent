# RAG Agent

A configurable RAG (Retrieval-Augmented Generation) agent with fixed input/output schemas that can be attached to any index.

## Features

- ✅ **Fixed Input Schema**: Accepts NER data structure (normalized_query, original_query, intent, context, entities)
- ✅ **Fixed Output Schema**: Returns RAGOutput format (rag_flow with status, response, citations)
- ✅ **Configurable for Any Index**: Define index fields and attach to any vector store
- ✅ **System Prompt Configuration**: Customizable system prompts
- ✅ **Environment Variable Support**: LLM, AI index endpoint/key, embedding model via env vars

## Quick Start

### 1. Set Environment Variables

```bash
# LLM Configuration
export RAG_LLM_PROVIDER=openai
export RAG_LLM_API_KEY=sk-...
export RAG_LLM_MODEL=gpt-4

# AI Index Configuration
export RAG_AI_INDEX_ENDPOINT=https://your-search-service.search.windows.net
export RAG_AI_INDEX_KEY=your-api-key

# Embedding Configuration
export RAG_EMBEDDING_PROVIDER=openai
export RAG_EMBEDDING_API_KEY=sk-...
export RAG_EMBEDDING_MODEL=text-embedding-ada-002
export RAG_EMBEDDING_DIMENSION=1536
```

### 2. Define Index Fields

```python
from src.agents.rag import RAGAgent

index_fields = [
    {
        "field_name": "chunk_id",
        "field_type": "String",
        "is_key": True,
        "retrievable": True,
        "searchable": True,
        "analyzer": "keyword"
    },
    {
        "field_name": "text_vector",
        "field_type": "SingleCollection",
        "dimension": 1536,
        "searchable": True
    },
    {
        "field_name": "chunk",
        "field_type": "String",
        "retrievable": True,
        "searchable": True,
        "analyzer": "standard"
    }
]
```

### 3. Create and Use RAG Agent

```python
# Create agent
agent = RAGAgent.create(
    system_prompt="You are a helpful AI assistant...",
    index_fields=index_fields,
    index_name="contracts_index",
    top_k=5
)

# Process NER data (fixed input schema)
ner_data = {
    "normalized_query": "Extract key terms from contracts",
    "original_query": "Analyze contracts",
    "intent": "contract_analysis",
    "context": "Focus on PBM contracts",
    "entities": [
        {"text": "Rofloxisolo", "label": "PRODUCT", "normalized": "Rofloxisolo"}
    ]
}

# Get output (fixed output schema)
rag_output = agent.process(ner_data)
print(rag_output.rag_flow.response)
```

## Input Schema

The RAG agent expects a fixed input schema from NER data:

```python
{
    "normalized_query": str,      # Required - query for retrieval
    "original_query": str,         # Required - original user query
    "intent": str | List[str],     # Optional - user intent(s)
    "context": str,                # Optional - additional context
    "entities": List[Entity],      # Optional - extracted entities
    "reasoning": str               # Optional - NER reasoning
}
```

## Output Schema

The RAG agent returns a fixed output schema:

```python
{
    "rag_output": {
        "rag_flow": {
            "status": "Success" | "Failure" | "Pending",
            "response": str,              # Generated answer
            "citations": [
                {
                    "source": str,
                    "chunk_id": str,
                    "text": str | None,
                    "score": float | None
                }
            ]
        }
    }
}
```

## Configuration

### System Prompt

Define the system prompt that guides the LLM's behavior:

```python
system_prompt = """You are a helpful AI assistant that answers questions based on provided context.
Always cite your sources when referencing information from the context."""
```

### Index Fields

Define the fields in your index:

```python
index_fields = [
    {
        "field_name": "chunk_id",
        "field_type": "String",
        "is_key": True,
        "retrievable": True,
        "filterable": False,
        "sortable": True,
        "searchable": True,
        "analyzer": "keyword"
    },
    {
        "field_name": "text_vector",
        "field_type": "SingleCollection",
        "dimension": 1536,
        "searchable": True
    }
]
```

### Configuration

The RAG agent follows AI systems design with **all required configurations**:

#### Required Configurations

1. **System Prompt** (`system_prompt`): System prompt for the LLM
2. **Index Fields** (`index_fields`): List of all AI fields in the index - defines the schema
3. **Index Name** (`index_name`): Name of the AI index
4. **AI Index Provider** (`ai_index_provider` or `env_config`): AI Index provider configuration
5. **Embedding Provider** (`embedding_provider` or `env_config`): Embedding provider configuration
6. **LLM Provider** (`llm_provider` or `env_config`): LLM provider configuration

#### Environment Variables

All configuration can be loaded from environment variables with `RAG_` prefix:

**AI Index Configuration (REQUIRED):**
- `RAG_AI_INDEX_PROVIDER_TYPE`: AI Index provider type (azure, pinecone, weaviate, qdrant, etc.)
- `RAG_AI_INDEX_ENDPOINT`: AI Index endpoint URL
- `RAG_AI_INDEX_KEY`: AI Index API key
- `RAG_AI_INDEX_NAME`: AI Index name

**LLM Configuration (REQUIRED):**
- `RAG_LLM_PROVIDER_TYPE`: LLM provider type (openai, azure, anthropic, etc.)
- `RAG_LLM_API_KEY`: LLM API key
- `RAG_LLM_MODEL`: LLM model name
- `RAG_LLM_ENDPOINT`: LLM endpoint URL (for Azure, etc.)

**Embedding Configuration (REQUIRED):**
- `RAG_EMBEDDING_PROVIDER_TYPE`: Embedding provider type (openai, azure, cohere, etc.)
- `RAG_EMBEDDING_API_KEY`: Embedding API key
- `RAG_EMBEDDING_MODEL`: Embedding model name
- `RAG_EMBEDDING_ENDPOINT`: Embedding endpoint URL (for Azure, etc.)
- `RAG_EMBEDDING_DIMENSION`: Embedding dimension (must be > 0)

**AI Search Configuration (OPTIONAL):**
- `RAG_AI_SEARCH_PROVIDER_TYPE`: AI Search provider type (optional)
- `RAG_AI_SEARCH_ENDPOINT`: AI Search endpoint URL (optional)
- `RAG_AI_SEARCH_KEY`: AI Search API key (optional)

## Architecture

```
RAGAgent (AI Systems Design)
├── Core Init (Dependency Injection)
│   ├── RAGAgentSettings (all required configurations)
│   ├── Provider Interfaces (AIIndexProvider, EmbeddingProvider, LLMProvider)
│   └── Configuration Validation (all required configs validated)
├── Input Parser (validates NER data)
├── RAG Pipeline (Retriever → Augmented → Generation)
│   ├── Retriever Agent (vector/hybrid/keyword)
│   │   └── Uses AIIndexProvider + EmbeddingProvider
│   ├── Augmented Agent (context expansion, reranking)
│   │   └── Uses AIIndexProvider
│   └── Generation Agent (LLM-based answer generation)
│       └── Uses LLMProvider
└── Response Formatter (validates RAGOutput)
```

### AI Systems Design Principles

1. **Dependency Injection**: Providers are injected via configuration or directly
2. **Provider Abstraction**: Works with any AI index and AI search provider
3. **Configuration as Code**: All required configurations explicitly defined
4. **Separation of Concerns**: Clear separation between config, providers, and pipeline
5. **Backward Compatibility**: Supports both new provider interfaces and legacy interfaces

## Components

### Core Components

- **RAGAgent**: Main agent class with fixed schemas and AI systems design
  - Core init with dependency injection
  - Works with any AI index and AI search provider
  - All required configurations validated

- **RAGAgentSettings**: Complete agent settings
  - System prompt (REQUIRED)
  - Index fields (REQUIRED) - defines all AI fields
  - Index name (REQUIRED)
  - Provider configurations (injected or from env_config)
  - Retrieval, augmentation, and generation configurations

- **RAGAgentConfig**: Environment variable configuration
  - Loads from environment variables with `RAG_` prefix
  - Validates all required configurations
  - Supports any AI index and AI search provider

- **RAGAgentBuilder**: Factory for creating configured agents
  - Uses dependency injection
  - Creates providers from configuration
  - Supports provider abstraction

### Provider Interfaces

- **AIIndexProvider**: Abstract interface for AI Index providers
  - Supports Azure Cognitive Search, Pinecone, Weaviate, Qdrant, etc.
  - Methods: `search()`, `hybrid_search()`, `keyword_search()`

- **EmbeddingProvider**: Abstract interface for Embedding providers
  - Supports OpenAI, Azure OpenAI, Cohere, etc.
  - Methods: `embed_query()`, `embed_documents()`

- **LLMProvider**: Abstract interface for LLM providers
  - Supports OpenAI, Azure OpenAI, Anthropic, etc.
  - Methods: `generate()`

### Supporting Components

- **SchemaValidator**: Validates input/output schemas
- **RAGInputParser**: Parses NER data to pipeline inputs
- **RAGResponseFormatter**: Formats pipeline output to RAGOutput
- **IndexFieldConfig**: Configuration for index fields (works with any AI fields)

## Examples

### Example 1: Using Environment Configuration

```python
from src.agents.rag import RAGAgent, RAGAgentConfig

# Load configuration from environment variables
env_config = RAGAgentConfig()

# Define index fields (all AI fields in the index)
index_fields = [
    {
        "field_name": "chunk_id",
        "field_type": "String",
        "is_key": True,
        "searchable": True
    },
    {
        "field_name": "text_vector",
        "field_type": "SingleCollection",
        "dimension": 1536,
        "searchable": True
    }
]

# Create RAG agent
agent = RAGAgent.create(
    system_prompt="You are a helpful assistant...",
    index_fields=index_fields,
    index_name="my_index",
    env_config=env_config,
    top_k=10
)
```

### Example 2: Using Provider Injection

```python
from src.agents.rag import RAGAgent
from src.agents.rag.providers_impl import (
    AzureAIIndexProvider,
    OpenAIEmbeddingProvider,
    OpenAILLMProvider
)

# Create providers
ai_index_provider = AzureAIIndexProvider(
    endpoint="https://your-search.search.windows.net",
    api_key="your-key",
    index_name="my_index"
)

embedding_provider = OpenAIEmbeddingProvider(
    api_key="your-key",
    model="text-embedding-ada-002",
    dimension=1536
)

llm_provider = OpenAILLMProvider(
    api_key="your-key",
    model="gpt-4"
)

# Define index fields
index_fields = [...]  # Same as above

# Create RAG agent with injected providers
agent = RAGAgent.create(
    system_prompt="You are a helpful assistant...",
    index_fields=index_fields,
    index_name="my_index",
    ai_index_provider=ai_index_provider,
    embedding_provider=embedding_provider,
    llm_provider=llm_provider,
    top_k=10
)
```

### Example 3: Processing with AgentState

```python
# Process NER data (fixed input schema)
agent_state = {
    "ner_data": {
        "normalized_query": "Extract key terms from contracts",
        "original_query": "What are the key terms in the contracts?",
        "intent": ["extract", "analyze"],
        "entities": [
            {"text": "contracts", "label": "DOCUMENT_TYPE"}
        ]
    }
}

# Process and get RAG output
rag_output = agent.process(agent_state)

# Update agent state with RAG output
agent_state["rag_output"] = {
    "rag_flow": {
        "status": rag_output.rag_flow.status.value,
        "response": rag_output.rag_flow.response,
        "citations": [
            {
                "source": cit.source,
                "chunk_id": cit.chunk_id,
                "text": cit.text,
                "score": cit.score
            }
            for cit in rag_output.rag_flow.citations
        ]
    }
}
```

