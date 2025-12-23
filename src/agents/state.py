"""
State Management Module
=======================

This module defines the shared state schema for the RIAA Prime application.
It serves as the "Single Source of Truth" passed between the Orchestrator,
NER Agent, and Tool Agents throughout the lifecycle of a user request.

Architecture:
    We use Pydantic models to enforce strict typing and validation.
    This ensures that if an agent produces invalid data (e.g. missing session_id),
    the system catches it early rather than crashing later.

Key Components:
    - AgentState: The root object holding all request data.
    - NERData: Structured output from the Named Entity Recognition agent.
    - OrchestratorPlan: The execution strategy decided by the Supervisor.
    - Tool Outputs: Standardized wrappers for RAG and SQL results.
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from datetime import datetime
from src.agents.enums import AgentStatus, ExecutionMode, EntityLabel
import uuid


# --- BASE MODEL (The Optimization) ---

class BaseAgentModel(BaseModel):
    """
    All RIAA Prime models inherit from this.
    It ensures that Enums (like AgentStatus) are always converted to simple strings when generating JSON.
    """

    class Config:
        arbitrary_types_allowed = True
        use_enum_values = True
        populate_by_name = True

class AgentAction(BaseAgentModel):
    agent: str
    action: str
    timestamp: str
    latency_ms: float

# --- 1. NER & MEMORY MODELS ---


class Entity(BaseAgentModel):
    """Represents a single extracted business entity (e.g., 'Pro-X')."""

    text: str = Field(..., description="Raw text extracted from user query")
    label: EntityLabel = Field(..., description="Entity type (e.g., PRODUCT, ORG)")
    normalized: Optional[str] = Field(
        None, description="Standardized value for DB lookup"
    )


class MemoryContext(BaseAgentModel):
    """
    Context retrieved from previous conversation turns.
    Crucial for resolving pronouns ('it', 'them') and handling follow-ups.
    """

    last_query: Optional[str] = None
    last_entities: List[str] = Field(
        default_factory=list, description="Entities extracted from the last turn"
    )

    # Capture the full answer the user saw (Text + Data)
    last_response_text: Optional[str] = Field(
        None, description="The final text answer given to the user"
    )
    last_response_data: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Structured data returned (e.g. rows from SQL)",
    )

    # We keep this for technical follow-ups (e.g. 'Modify that query to filter by region')
    last_executed_sql: Optional[str] = None


class NERData(BaseAgentModel):
    """
    Structured output from the NER Agent.
    Updated to capture narrative Intent and Context.
    """

    status: AgentStatus = AgentStatus.PENDING
    normalized_query: str = Field(..., description="The query rewritten for clarity")
    original_query: str
    intent: str = Field(
        ..., description="A concise paragraph summarizing the business goal."
    )
    context: str = Field(
        ..., description="Detailed background on scope, documents, and constraints."
    )
    entities: List[Entity] = Field(default_factory=list)
    reasoning: Optional[str] = Field(None, description="Chain-of-thought explanation")
    memory_context: MemoryContext = Field(default_factory=MemoryContext)


# --- 2. ORCHESTRATOR MODELS ---


class PlanStep(BaseAgentModel):
    """A single step in the execution plan (e.g., 'Call SQL Agent')."""

    step_id: str = Field(..., description="Unique identifier (e.g., 'step_1')")
    agent: str = Field(..., description="Name of the tool/agent (RAG, SQL)")
    datasource: str = Field(
        default="trino", description="Specific data source for the agent"
    )
    input_task: str = Field(
        ..., alias="input", description="Specific instruction for the agent"
    )
    dependency: Optional[str] = Field(
        None,
        description="Data needed from another agent before running, Step ID this step depends on",
    )


class OrchestratorPlan(BaseAgentModel):
    """
    The execution strategy decided by the Supervisor.
    Populated after the 'Planning' phase.
    """

    agent_decision: str
    execution_mode: ExecutionMode
    reasoning: str = Field(..., description="Why this plan was chosen")
    plan: List[PlanStep] = Field(default_factory=list)


# --- 3. AGENT OUTPUT MODELS ---


class RAGCitation(BaseAgentModel):
    """Source tracking for unstructured data."""

    source: str
    chunk_id: str
    text: Optional[str] = None
    score: Optional[float] = None


class RAGFlow(BaseAgentModel):
    """The actual payload returned by the RAG process."""

    status: AgentStatus = AgentStatus.PENDING
    response: Optional[str] = None
    citations: List[RAGCitation] = Field(default_factory=list)


class RAGOutput(BaseAgentModel):
    """Wrapper for RAG output to match the system JSON structure."""

    rag_flow: RAGFlow


class TemplateMatchInfo(BaseAgentModel):
    """Template matching details from SQL Agent."""

    template_id: str = Field(..., description="Matched template identifier")
    confidence: float = Field(..., description="Match confidence (0-1)")
    method: str = Field(
        default="template", description="Matching method: 'template' or 'llm_fallback'"
    )
    similarity_score: float = Field(
        default=0.0, description="Semantic similarity score"
    )
    intent_score: float = Field(default=0.0, description="Intent match score")
    entity_score: float = Field(default=0.0, description="Entity coverage score")
    missing_entities: List[str] = Field(
        default_factory=list, description="Entities not found in query"
    )


class DataInsight(BaseAgentModel):
    """Automated insight from query results."""

    type: str = Field(
        ...,
        description="Insight type: distribution, ranking, comparison, anomaly, trend",
    )
    description: str = Field(..., description="Human-readable insight description")
    confidence: float = Field(..., description="Confidence in this insight (0-1)")
    supporting_data: Dict[str, Any] = Field(
        default_factory=dict, description="Additional data supporting the insight"
    )


class SQLExecutionMetadata(BaseAgentModel):
    """Detailed execution metrics."""

    execution_time_ms: int = Field(
        ..., description="Query execution time in milliseconds"
    )
    rows_returned: int = Field(..., description="Number of rows returned")
    columns: List[str] = Field(default_factory=list, description="Column names")
    truncated: bool = Field(default=False, description="Whether results were truncated")
    auto_fixed: bool = Field(
        default=False, description="Whether query was automatically corrected"
    )
    fix_applied: Optional[str] = Field(
        None, description="Description of auto-fix applied"
    )


class SQLFlow(BaseAgentModel):
    """Enhanced SQL Agent output with template matching and insights."""

    status: AgentStatus = AgentStatus.PENDING
    sql_query: Optional[str] = Field(None, description="The executed SQL statement")
    sql_engine: str = "trino"

    # Existing field (keep this)
    data: List[Dict[str, Any]] = Field(
        default_factory=list, description="Rows returned from DB"
    )
    retry_count: int = 0

    # NEW FIELDS - SQL Agent enhancements
    template_match: Optional[TemplateMatchInfo] = Field(
        None, description="Template matching details"
    )
    insights: List[DataInsight] = Field(
        default_factory=list, description="Automated insights from results"
    )
    recommendations: List[str] = Field(
        default_factory=list, description="Follow-up query suggestions"
    )
    data_quality_notes: List[str] = Field(
        default_factory=list, description="Data quality observations"
    )
    execution_metadata: Optional[SQLExecutionMetadata] = Field(
        None, description="Execution performance metrics"
    )

    # Error handling
    error_message: Optional[str] = Field(
        None, description="Error details if status is FAILURE"
    )
    error_type: Optional[str] = Field(None, description="Error category")


class SQLOutput(BaseAgentModel):
    """Wrapper for SQL output to match the system JSON structure."""

    sql_flow: SQLFlow


# --- 4. FINAL RESPONSE ---


class FinalResponseData(BaseAgentModel):
    """The synthesized answer presented to the user."""

    text: str
    type: str = "mixed"
    data: List[Dict[str, Any]] = Field(default_factory=list)
    citations: List[RAGCitation] = Field(default_factory=list)


class ExecutionMetadata(BaseAgentModel):
    """Debugging info explaining how the answer was derived."""

    execution_flow: str
    execution_reasoning: Dict[str, str]


class MemoryMetadata(BaseAgentModel):
    """Pointers for conversation history tracking."""

    message_uuid: str
    parent_uuid: str
    assistant_uuid: str


# --- MAIN STATE CLASS ---


class AgentState(BaseAgentModel):
    """
    The Single Source of Truth (SSOT).
    This object is passed into every agent function and returned with updates.
    It represents the exact snapshot of a request at any point in time.
    """

    # 1. Input Metadata (Immutable)
    session_id: str
    user_id: str
    message_uuid: str = Field(default_factory=lambda: str(uuid.uuid4()))
    parent_uuid: Optional[str] = None
    assistant_uuid: Optional[str] = None
    query: str
    input_data: Optional[Dict[str, Any]] = None  # ADD THIS TOO (for compatibility)
    audit_log: List[AgentAction] = Field(default_factory=list)

    # 2. Derived Intelligence (Populated by Agents)
    ner_data: Optional[NERData] = None
    orchestrator_plan: Optional[OrchestratorPlan] = None

    # 3. Tool Outputs (Populated by Tools)
    rag_output: Optional[RAGOutput] = None
    sql_output: Optional[SQLOutput] = None

    # NEW: Flexible tool outputs for multi-agent results
    tool_outputs: Optional[Dict[str, Any]] = Field(
        default_factory=dict,
        description="Generic tool outputs: {'sql': {...}, 'rag': {...}, 'custom': {...}}",
    )

    # 4. Final Result (Populated by Response Builder)
    final_response: Optional[FinalResponseData] = None
    reasoning: Optional[ExecutionMetadata] = None
    memory_metadata: Optional[MemoryMetadata] = None

    # 5. Global Status
    status: AgentStatus = AgentStatus.PENDING
    error_message: Optional[str] = None
    agent_status: Optional[str] = None  # ADD THIS for compatibility
