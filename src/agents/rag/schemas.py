"""
RAG Input/Output Schemas
========================

Defines and validates input and output schemas for the RAG pipeline.
Ensures type safety and compatibility with the system structure.
"""

from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field, field_validator
from src.agents.enums import AgentStatus


class RAGInputSchema(BaseModel):
    """
    Input schema for RAG pipeline.
    
    Expected input structure from NER data:
    {
        "normalized_query": str,      # Required - query for retrieval
        "original_query": str,        # Required - original user query
        "intent": str | List[str],    # Optional - user intent(s)
        "context": str,               # Optional - additional context
        "entities": List[Dict[str, Any]],     # Optional - extracted entities
        "reasoning": str              # Optional - NER reasoning
    }
    """
    normalized_query: str = Field(..., description="Normalized query for retrieval")
    original_query: str = Field(..., description="Original user query")
    intent: Optional[str | List[str]] = Field(None, description="User intent(s)")
    context: Optional[str] = Field(None, description="Additional context string")
    entities: List[Dict[str, Any]] = Field(default_factory=list, description="Extracted entities")
    reasoning: Optional[str] = Field(None, description="NER reasoning")
    
    @field_validator('normalized_query')
    @classmethod
    def validate_normalized_query(cls, v: str) -> str:
        """Validate normalized_query is not empty."""
        if not v or not v.strip():
            raise ValueError("normalized_query cannot be empty")
        return v.strip()
    
    @field_validator('original_query')
    @classmethod
    def validate_original_query(cls, v: str) -> str:
        """Validate original_query is not empty."""
        if not v or not v.strip():
            raise ValueError("original_query cannot be empty")
        return v.strip()
    
    @field_validator('entities')
    @classmethod
    def validate_entities(cls, v: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Validate entity structure."""
        for entity in v:
            if not isinstance(entity, dict):
                raise ValueError("Each entity must be a dictionary")
            if "text" not in entity:
                raise ValueError("Entity must have 'text' field")
            if "label" not in entity:
                raise ValueError("Entity must have 'label' field")
        return v


class RAGOutputSchema(BaseModel):
    """
    Output schema for RAG pipeline.
    
    Expected output structure matching RAGOutput:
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
    """
    rag_output: Dict[str, Any] = Field(..., description="RAG output structure")
    
    @field_validator('rag_output')
    @classmethod
    def validate_rag_output(cls, v: Dict[str, Any]) -> Dict[str, Any]:
        """Validate RAG output structure."""
        if "rag_flow" not in v:
            raise ValueError("rag_output must contain 'rag_flow'")
        
        rag_flow = v["rag_flow"]
        if not isinstance(rag_flow, dict):
            raise ValueError("rag_flow must be a dictionary")
        
        # Validate required fields
        if "status" not in rag_flow:
            raise ValueError("rag_flow must contain 'status'")
        if "response" not in rag_flow:
            raise ValueError("rag_flow must contain 'response'")
        if "citations" not in rag_flow:
            raise ValueError("rag_flow must contain 'citations'")
        
        # Validate status
        status = rag_flow["status"]
        if status not in ["Success", "Failure", "Pending"]:
            raise ValueError(f"Invalid status: {status}")
        
        # Validate citations
        citations = rag_flow["citations"]
        if not isinstance(citations, list):
            raise ValueError("citations must be a list")
        
        for citation in citations:
            if not isinstance(citation, dict):
                raise ValueError("Each citation must be a dictionary")
            if "source" not in citation:
                raise ValueError("Citation must have 'source' field")
        
        return v


class SchemaValidator:
    """
    Validator for RAG input and output schemas.
    """
    
    @staticmethod
    def validate_input(ner_data: Dict[str, Any]) -> RAGInputSchema:
        """
        Validate input schema from NER data.
        
        Args:
            ner_data: NER data dictionary
            
        Returns:
            Validated RAGInputSchema
            
        Raises:
            ValueError: If validation fails
        """
        try:
            return RAGInputSchema(**ner_data)
        except Exception as e:
            raise ValueError(f"Input validation failed: {str(e)}")
    
    @staticmethod
    def validate_output(rag_output: Dict[str, Any]) -> RAGOutputSchema:
        """
        Validate output schema.
        
        Args:
            rag_output: RAG output dictionary
            
        Returns:
            Validated RAGOutputSchema
            
        Raises:
            ValueError: If validation fails
        """
        try:
            return RAGOutputSchema(rag_output=rag_output)
        except Exception as e:
            raise ValueError(f"Output validation failed: {str(e)}")
    
