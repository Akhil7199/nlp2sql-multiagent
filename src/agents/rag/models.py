"""
RAG Agent Models
================

Pydantic models for RAG agent data structures.
Enforces type safety and validation for all RAG operations.
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from src.agents.enums import AgentStatus
from src.agents.state import BaseAgentModel


class RetrievedChunk(BaseModel):
    """Represents a single retrieved document chunk."""
    chunk_id: str = Field(..., description="Unique identifier for the chunk")
    text: str = Field(..., description="The actual text content")
    source: str = Field(..., description="Source document identifier")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    score: Optional[float] = Field(None, description="Relevance score from retrieval")
    embedding: Optional[List[float]] = Field(None, description="Embedding vector")


class RetrievalResult(BaseModel):
    """Result from the Retriever Agent."""
    status: AgentStatus = AgentStatus.PENDING
    query: str = Field(..., description="The original query")
    chunks: List[RetrievedChunk] = Field(default_factory=list, description="Retrieved chunks")
    total_chunks: int = Field(0, description="Total number of chunks retrieved")
    retrieval_strategy: str = Field(..., description="Strategy used for retrieval")
    reasoning: Optional[str] = Field(None, description="Explanation of retrieval decisions")


class AugmentedContext(BaseModel):
    """Enhanced context after augmentation."""
    original_chunks: List[RetrievedChunk] = Field(..., description="Original retrieved chunks")
    augmented_chunks: List[RetrievedChunk] = Field(default_factory=list, description="Augmented chunks")
    reranked_chunks: List[RetrievedChunk] = Field(default_factory=list, description="Reranked chunks")
    context_summary: Optional[str] = Field(None, description="Summary of the context")
    augmentation_strategy: str = Field(..., description="Strategy used for augmentation")


class AugmentationResult(BaseModel):
    """Result from the Augmented Agent."""
    status: AgentStatus = AgentStatus.PENDING
    context: AugmentedContext = Field(..., description="Augmented context")
    query: Optional[str] = Field(None, description="Original query (for generation)")
    reasoning: Optional[str] = Field(None, description="Explanation of augmentation decisions")


class GenerationConfig(BaseModel):
    """Configuration for answer generation."""
    temperature: float = Field(0.7, ge=0.0, le=2.0, description="LLM temperature")
    max_tokens: int = Field(1000, gt=0, description="Maximum tokens in response")
    top_p: float = Field(1.0, ge=0.0, le=1.0, description="Nucleus sampling parameter")
    system_prompt: Optional[str] = Field(None, description="System prompt override")
    include_citations: bool = Field(True, description="Whether to include citations")


class GeneratedAnswer(BaseModel):
    """Final generated answer."""
    answer: str = Field(..., description="The generated answer text")
    citations: List[str] = Field(default_factory=list, description="Source citations")
    confidence_score: Optional[float] = Field(None, ge=0.0, le=1.0, description="Confidence in the answer")
    reasoning: Optional[str] = Field(None, description="Generation reasoning")


class GenerationResult(BaseModel):
    """Result from the Generation Agent."""
    status: AgentStatus = AgentStatus.PENDING
    answer: GeneratedAnswer = Field(..., description="Generated answer")
    tokens_used: Optional[int] = Field(None, description="Number of tokens consumed")
    model_used: str = Field(..., description="LLM model identifier")
    reasoning: Optional[str] = Field(None, description="Explanation of generation decisions")


class RAGPipelineState(BaseModel):
    """Complete state of the RAG pipeline."""
    query: str = Field(..., description="Original user query")
    intent: List[str] = Field(default_factory=list, description="Detected user intents")
    context: Dict[str, Any] = Field(default_factory=dict, description="Additional context/metadata")
    retrieval_result: Optional[RetrievalResult] = None
    augmentation_result: Optional[AugmentationResult] = None
    generation_result: Optional[GenerationResult] = None
    error_message: Optional[str] = None
    status: AgentStatus = AgentStatus.PENDING

    class Config:
        arbitrary_types_allowed = True
        use_enum_values = True

