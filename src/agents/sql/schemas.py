# src/agents/sql/schemas.py
"""
SQL Agent Input/Output Schemas
Following RIAA Prime conventions for agent I/O
"""

from typing import List, Dict, Any, Optional, Literal
from pydantic import BaseModel, Field
from datetime import datetime


class TemplateMatch(BaseModel):
    """Template matching result"""

    template_id: str
    confidence: float
    method: Literal["template", "llm_fallback"]
    similarity_score: float
    intent_score: float
    entity_score: float
    missing_entities: List[str] = []


class SQLValidation(BaseModel):
    """SQL validation result"""

    is_valid: bool
    errors: List[str] = []
    warnings: List[str] = []
    complexity: Literal["SIMPLE", "MEDIUM", "COMPLEX", "VERY_COMPLEX"]


class ExecutionMetadata(BaseModel):
    """SQL execution metadata"""

    execution_time_ms: int
    rows_returned: int
    columns: List[str]
    truncated: bool
    auto_fixed: bool = False
    fix_applied: Optional[str] = None


class DataInsight(BaseModel):
    """Data analysis insight"""

    type: Literal["distribution", "ranking", "comparison", "anomaly", "trend"]
    description: str
    confidence: float
    supporting_data: Dict[str, Any] = {}


class SQLAgentInput(BaseModel):
    """
    Input to SQL Agent from AgentState
    Extracted from NER Agent output via Supervisor routing
    """

    query: str = Field(..., description="Original user query")
    normalized_query: str = Field(..., description="Cleaned query from NER")
    intent: Optional[str] = Field(None, description="Query intent from NER")
    entities: Dict[str, List[str]] = Field(
        default_factory=dict, description="Extracted entities by type from NER"
    )
    context: Optional[str] = Field(None, description="Additional context from NER")

    class Config:
        json_schema_extra = {
            "example": {
                "query": "Show me GTN for Rofloxisolo with Zinc PBM",
                "normalized_query": "Show me gross to net waterfall for Rofloxisolo with Zinc PBM",
                "intent": "aggregation",
                "entities": {"PRODUCT": ["Rofloxisolo"], "ORG": ["Zinc PBM"]},
                "context": "User wants quarterly financial breakdown",
            }
        }


class SQLAgentOutput(BaseModel):
    """
    Output from SQL Agent to be added to AgentState
    Fixed schema following RAG Agent pattern
    """

    status: Literal["success", "error", "no_match"] = Field(
        ..., description="Execution status"
    )

    sql_query: Optional[str] = Field(None, description="Generated SQL query")

    template_match: Optional[TemplateMatch] = Field(
        None, description="Template matching details"
    )

    validation: Optional[SQLValidation] = Field(
        None, description="SQL validation results"
    )

    results: Optional[Dict[str, Any]] = Field(
        None, description="Query execution results with data"
    )

    insights: List[DataInsight] = Field(
        default_factory=list, description="Automated data insights"
    )

    recommendations: List[str] = Field(
        default_factory=list, description="Follow-up recommendations"
    )

    data_quality_notes: List[str] = Field(
        default_factory=list, description="Data quality observations"
    )

    execution_metadata: Optional[ExecutionMetadata] = Field(
        None, description="Execution metrics and metadata"
    )

    error_message: Optional[str] = Field(
        None, description="Error details if status is error"
    )

    error_type: Optional[str] = Field(None, description="Error category")

    timestamp: datetime = Field(
        default_factory=datetime.utcnow, description="Response generation timestamp"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "status": "success",
                "sql_query": "SELECT ... FROM transaction_master WHERE ...",
                "template_match": {
                    "template_id": "trino_57cdb33e",
                    "confidence": 0.9025,
                    "method": "template",
                },
                "results": {"rows": [...], "columns": [...], "total_rows": 34},
                "insights": [
                    {
                        "type": "distribution",
                        "description": "High concentration: top 20% accounts for 77.7%",
                        "confidence": 0.85,
                    }
                ],
                "execution_metadata": {
                    "execution_time_ms": 5421,
                    "rows_returned": 34,
                    "columns": ["PBM Name", "Brand Name", ...],
                    "truncated": False,
                },
            }
        }


class SQLAgentConfig(BaseModel):
    """Configuration for SQL Agent"""

    # Template matching
    similarity_weight: float = 0.50
    intent_weight: float = 0.25
    entity_weight: float = 0.25
    min_confidence: float = 0.75
    missing_entity_penalty: float = 0.05

    # SQL execution
    query_timeout_seconds: int = 30
    max_rows_limit: int = 10000
    result_truncate_at: int = 100

    # LLM fallback
    enable_llm_fallback: bool = True
    llm_model: str = "gpt-4o-mini"

    # Vector store
    vector_dimensions: int = 384
    search_top_k: int = 4
    min_similarity: float = 0.70

    # Feature flags
    enable_enhanced_response: bool = True
    enable_auto_save_templates: bool = True
    enable_sql_validation: bool = True
