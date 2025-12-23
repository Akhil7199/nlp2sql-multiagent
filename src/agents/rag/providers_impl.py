"""
AI Index and Search Provider Implementations
=============================================
Strictly compatible with azure-search-documents==11.6.0
"""

from typing import List, Dict, Any, Optional
from src.agents.rag.providers import (
    AIIndexProvider,
    EmbeddingProvider,
    LLMProvider
)
from src.agents.rag.models import RetrievedChunk
import logging

logger = logging.getLogger(__name__)

# ============================================================================
# AI Index Provider Implementations
# ============================================================================

class AzureAIIndexProvider(AIIndexProvider):
    """Azure Cognitive Search implementation of AIIndexProvider."""
    
    def __init__(
        self,
        endpoint: str,
        api_key: str,
        index_name: str,
        additional_config: Optional[Dict[str, Any]] = None
    ):
        from azure.search.documents import SearchClient
        from azure.core.credentials import AzureKeyCredential
        
        self.endpoint = endpoint
        self.api_key = api_key
        self.index_name = index_name
        self.additional_config = additional_config or {}
        
        credential = AzureKeyCredential(api_key)
        self.client = SearchClient(
            endpoint=endpoint,
            index_name=index_name,
            credential=credential
        )
        logger.info(f"AzureAIIndexProvider initialized for index: {index_name}")
    
    def search(
        self,
        query_vector: List[float],
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        vector_field: Optional[str] = None
    ) -> List[RetrievedChunk]:
        """Perform vector similarity search."""
        
        from azure.search.documents.models import VectorizedQuery

        vector_field = vector_field or "text_vector"
        
        # Disable filters to prevent schema errors
        filter_string = None 
        
        # Create Query Object
        vector_query = VectorizedQuery(
            vector=query_vector, 
            k_nearest_neighbors=top_k, 
            fields=vector_field
        )

        # Search
        results = self.client.search(
            search_text=None,
            vector_queries=[vector_query],
            top=top_k,
            filter=filter_string
        )
        
        chunks = []
        for result in results:
            # FIX: Extract 'title' or 'source' and pass it to the model
            # We try 'title' first, then 'source', then fallback to 'Unknown'
            source_name = result.get("title") or result.get("source") or "Unknown Document"
            
            chunk = RetrievedChunk(
                chunk_id=str(result.get("chunk_id", "")),
                text=result.get("chunk", ""),
                source=source_name,  # <--- THIS WAS MISSING
                metadata=dict(result),
                score=result.get("@search.score", 0.0)
            )
            chunks.append(chunk)
        
        return chunks
    
    def hybrid_search(
        self,
        query_vector: List[float],
        query_text: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        vector_field: Optional[str] = None,
        text_fields: Optional[List[str]] = None,
        alpha: float = 0.7
    ) -> List[RetrievedChunk]:
        """Perform hybrid (vector + keyword) search."""
        from azure.search.documents.models import VectorizedQuery

        vector_field = vector_field or "text_vector"
        text_fields = text_fields or ["chunk"]
        
        filter_string = None
        
        vector_query = VectorizedQuery(
            vector=query_vector, 
            k_nearest_neighbors=top_k, 
            fields=vector_field
        )

        results = self.client.search(
            search_text=query_text,
            vector_queries=[vector_query],
            search_fields=text_fields,
            top=top_k,
            filter=filter_string,
            query_type="simple" 
        )
        
        chunks = []
        for result in results:
            # FIX: Extract source here too
            source_name = result.get("title") or result.get("source") or "Unknown Document"
            
            chunk = RetrievedChunk(
                chunk_id=str(result.get("chunk_id", "")),
                text=result.get("chunk", ""),
                source=source_name, # <--- FIX APPLIED
                metadata=dict(result),
                score=result.get("@search.score", 0.0)
            )
            chunks.append(chunk)
        
        return chunks

    def keyword_search(
        self,
        query_text: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        text_fields: Optional[List[str]] = None
    ) -> List[RetrievedChunk]:
        """Perform keyword/text search."""
        text_fields = text_fields or ["chunk"]
        filter_string = None
        
        results = self.client.search(
            search_text=query_text,
            search_fields=text_fields,
            top=top_k,
            filter=filter_string
        )
        
        chunks = []
        for result in results:
            # FIX: Extract source here too
            source_name = result.get("title") or result.get("source") or "Unknown Document"
            
            chunk = RetrievedChunk(
                chunk_id=str(result.get("chunk_id", "")),
                text=result.get("chunk", ""),
                source=source_name, # <--- FIX APPLIED
                metadata=dict(result),
                score=result.get("@search.score", 0.0)
            )
            chunks.append(chunk)
        return chunks
    
    def get_index_name(self) -> str: return self.index_name
    def get_vector_fields(self) -> List[str]: return ["text_vector"]
    def get_text_fields(self) -> List[str]: return ["chunk", "title"]


# --- Placeholder Classes for other providers ---
class PineconeAIIndexProvider(AIIndexProvider):
    def __init__(self, *args, **kwargs): pass
    def search(self, *args, **kwargs): return []
    def hybrid_search(self, *args, **kwargs): return []
    def keyword_search(self, *args, **kwargs): return []
    def get_index_name(self): return "pinecone"
    def get_vector_fields(self): return []
    def get_text_fields(self): return []

class WeaviateAIIndexProvider(AIIndexProvider):
    def __init__(self, *args, **kwargs): pass
    def search(self, *args, **kwargs): return []
    def hybrid_search(self, *args, **kwargs): return []
    def keyword_search(self, *args, **kwargs): return []
    def get_index_name(self): return "weaviate"
    def get_vector_fields(self): return []
    def get_text_fields(self): return []

class QdrantAIIndexProvider(AIIndexProvider):
    def __init__(self, *args, **kwargs): pass
    def search(self, *args, **kwargs): return []
    def hybrid_search(self, *args, **kwargs): return []
    def keyword_search(self, *args, **kwargs): return []
    def get_index_name(self): return "qdrant"
    def get_vector_fields(self): return []
    def get_text_fields(self): return []

class OpenAIEmbeddingProvider(EmbeddingProvider):
    def __init__(self, api_key: str, model: str, dimension: int, additional_config: Optional[Dict[str, Any]] = None):
        try: from openai import OpenAI
        except ImportError: raise ImportError("openai package is required.")
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.dimension = dimension
    def embed_query(self, text: str) -> List[float]:
        text = text.replace("\n", " ")
        response = self.client.embeddings.create(model=self.model, input=text)
        return response.data[0].embedding
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        cleaned_texts = [t.replace("\n", " ") for t in texts]
        response = self.client.embeddings.create(model=self.model, input=cleaned_texts)
        return [item.embedding for item in response.data]
    def get_dimension(self) -> int: return self.dimension
    def get_provider_name(self) -> str: return "openai"

class AzureEmbeddingProvider(EmbeddingProvider):
    def __init__(self, api_key: str, endpoint: str, model: str, dimension: int, additional_config: Optional[Dict[str, Any]] = None):
        try: from openai import AzureOpenAI
        except ImportError: raise ImportError("openai package is required.")
        self.additional_config = additional_config or {}
        self.client = AzureOpenAI(api_key=api_key, azure_endpoint=endpoint, api_version=self.additional_config.get("api_version", "2023-05-15"))
        self.model = model
        self.dimension = dimension
    def embed_query(self, text: str) -> List[float]:
        text = text.replace("\n", " ")
        response = self.client.embeddings.create(model=self.model, input=text)
        return response.data[0].embedding
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        cleaned_texts = [t.replace("\n", " ") for t in texts]
        response = self.client.embeddings.create(model=self.model, input=cleaned_texts)
        return [item.embedding for item in response.data]
    def get_dimension(self) -> int: return self.dimension
    def get_provider_name(self) -> str: return "azure"

class CohereEmbeddingProvider(EmbeddingProvider):
    def __init__(self, *args, **kwargs): pass
    def embed_query(self, text): return []
    def embed_documents(self, texts): return []
    def get_dimension(self): return 0
    def get_provider_name(self): return "cohere"

class OpenAILLMProvider(LLMProvider):
    def __init__(self, api_key: str, model: str, temperature: float = 0.7, max_tokens: int = 2000, additional_config: Optional[Dict[str, Any]] = None):
        try: from openai import OpenAI
        except ImportError: raise ImportError("openai package is required.")
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
    def generate(self, messages: List[Dict[str, str]], **kwargs) -> str:
        response = self.client.chat.completions.create(model=self.model, messages=messages, temperature=kwargs.get("temperature", self.temperature), max_tokens=kwargs.get("max_tokens", self.max_tokens))
        return response.choices[0].message.content
    def get_provider_name(self) -> str: return "openai"
    def get_model_name(self) -> str: return self.model

class AzureLLMProvider(LLMProvider):
    def __init__(self, api_key: str, endpoint: str, model: str, temperature: float = 0.7, max_tokens: int = 2000, additional_config: Optional[Dict[str, Any]] = None):
        try: from openai import AzureOpenAI
        except ImportError: raise ImportError("openai package is required.")
        self.additional_config = additional_config or {}
        self.client = AzureOpenAI(api_key=api_key, azure_endpoint=endpoint, api_version=self.additional_config.get("api_version", "2023-05-15"))
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
    def generate(self, messages: List[Dict[str, str]], **kwargs) -> str:
        response = self.client.chat.completions.create(model=self.model, messages=messages, temperature=kwargs.get("temperature", self.temperature), max_tokens=kwargs.get("max_tokens", self.max_tokens))
        return response.choices[0].message.content
    def get_provider_name(self) -> str: return "azure"
    def get_model_name(self) -> str: return self.model

class AnthropicLLMProvider(LLMProvider):
    def __init__(self, *args, **kwargs): pass
    def generate(self, *args, **kwargs): return ""
    def get_provider_name(self): return "anthropic"
    def get_model_name(self): return "claude"