# src/agents/sql/agent.py
"""
SQL Agent for RIAA Prime
Converts natural language to SQL queries using template matching + LLM fallback
Integrates with LangGraph state machine architecture
"""

from typing import Dict, Any, Optional
import logging
from datetime import datetime
import time

from src.agents.state import AgentState
from src.agents.enums import AgentStatus
from src.agents.sql.schemas import (
    SQLAgentInput,
    SQLAgentOutput,
    TemplateMatch,
    SQLValidation,
    ExecutionMetadata,
    DataInsight,
    SQLAgentConfig,
)

# Import your existing modules
from src.agents.sql.template_matching import TemplateMatchingService
from src.agents.sql.sql_generation import SQLGenerationService
from src.agents.sql.execution import SQLExecutionService
from src.agents.sql.enhancement import EnhancementService

# Import candidate store for auto-learning
from src.modules.candidate_store import CandidateStore

# Import LLM fallback service
from src.services.llm_fallback_service import llm_fallback_service

logger = logging.getLogger(__name__)


class SQLAgent:
    """
    SQL Agent for natural language to SQL conversion and execution

    Follows RIAA Prime conventions:
    - Pure function agent (stateless)
    - Takes AgentState input
    - Returns AgentState update dict
    - Immutable state updates
    """

    def __init__(
        self,
        config: Optional[SQLAgentConfig] = None,
        template_matcher: Optional[TemplateMatchingService] = None,
        sql_generator: Optional[SQLGenerationService] = None,
        sql_executor: Optional[SQLExecutionService] = None,
        enhancer: Optional[EnhancementService] = None,
    ):

        init_time = datetime.utcnow()
        """
        Initialize SQL Agent with injected dependencies

        Args:
            config: SQL Agent configuration
            template_matcher: Template matching service
            sql_generator: SQL generation service
            sql_executor: SQL execution service
            enhancer: Result enhancement service
        """
        self.config = config or SQLAgentConfig()

        # Dependency injection (can be mocked for testing)
        self.template_matcher = template_matcher or TemplateMatchingService(
            similarity_weight=self.config.similarity_weight,
            intent_weight=self.config.intent_weight,
            entity_weight=self.config.entity_weight,
            min_confidence=self.config.min_confidence,
        )

        self.sql_generator = sql_generator or SQLGenerationService(
            enable_llm_fallback=self.config.enable_llm_fallback,
            llm_model=self.config.llm_model,
        )

        self.sql_executor = sql_executor or SQLExecutionService(
            timeout_seconds=self.config.query_timeout_seconds,
            max_rows=self.config.max_rows_limit,
        )

        self.enhancer = enhancer or EnhancementService(
            enabled=self.config.enable_enhanced_response
        )
        self.init_latency = round((datetime.utcnow() - init_time).total_seconds(), 1)
        logger.info(f"SQL Agent initialized in {self.init_latency}s")

    async def __call__(self, state: AgentState) -> Dict[str, Any]:
        """
        LangGraph node function - pure function taking state and returning state update

        This is the main entry point called by LangGraph

        Args:
            state: Current AgentState from LangGraph

        Returns:
            Dict with state updates to be merged into AgentState
        """
        logger.info("🔷 SQL Agent executing...")

        try:
            # Extract input from state
            sql_input = self._extract_input_from_state(state)

            # Execute SQL agent pipeline
            sql_output = await self._execute_pipeline(sql_input)

            # Convert output to state update
            state_update = self._create_state_update(sql_output, state)

            logger.info(f"✅ SQL Agent completed: {sql_output.status}")
            return state_update

        except Exception as e:
            logger.error(f"❌ SQL Agent error: {str(e)}", exc_info=True)
            return self._create_error_state_update(str(e), state)

    def _extract_input_from_state(self, state: AgentState) -> SQLAgentInput:
        """
        Extract SQL Agent input from AgentState

        Pulls relevant data from NER output and supervisor plan
        """
        # Get data from NER agent (Pydantic model, not dict)
        ner_data = state.ner_data

        # Get original query
        query = state.query or state.input_data.get("query", "")

        # Extract normalized query and entities from NER
        normalized_query = ner_data.normalized_query if ner_data else query
        intent = ner_data.intent if ner_data else None

        # Convert Entity objects to dict format {type: [values]}
        entities = {}
        if ner_data and ner_data.entities:
            for entity in ner_data.entities:
                # entity.label might be string or EntityLabel enum
                if hasattr(entity.label, "value"):
                    entity_type = entity.label.value  # It's an enum
                else:
                    entity_type = str(entity.label)  # It's already a string

                if entity_type not in entities:
                    entities[entity_type] = []
                entities[entity_type].append(entity.text)

        context = ner_data.context if ner_data else None

        return SQLAgentInput(
            query=query,
            normalized_query=normalized_query,
            intent=intent,
            entities=entities,
            context=context,
        )

    def _has_useful_data(self, execution_result: Dict[str, Any]) -> bool:
        """
        Check if execution result contains useful (non-NULL) data

        Args:
            execution_result: Query execution result

        Returns:
            True if data contains at least one non-NULL value
        """
        data = execution_result.get("data", [])

        if not data:
            return False

        # Check if at least one row has at least one non-NULL value
        for row in data:
            if isinstance(row, dict):
                # Check if any value is not None/NULL
                if any(value is not None for value in row.values()):
                    return True

        return False

    async def _execute_pipeline(self, sql_input: SQLAgentInput) -> SQLAgentOutput:
        """
        Execute the complete SQL agent pipeline

        Pipeline stages:
        1. Template matching (vector search + scoring)
        2. SQL generation (template fill or LLM fallback)
        3. SQL validation
        4. SQL execution
        5. Result enhancement (insights + recommendations)
        6. Auto-learning (save successful LLM queries)
        """
        pipeline_start_time = datetime.utcnow()

        # Stage 1: Template Matching
        logger.info("  🔍 Stage 1: Template Matching...")
        template_match = self.template_matcher.match(
            query=sql_input.normalized_query,
            intent=sql_input.intent,
            entities=sql_input.entities,
        )

        # Initialize variables
        sql_query = None
        validation = None
        llm_fallback_used = False
        llm_fallback_explanation = None

        # Check if template match is sufficient
        if template_match.confidence >= self.config.min_confidence:
            # Stage 2A: Use Template
            logger.info(
                f"  ✅ Template Match: {template_match.template_id} ({template_match.confidence:.2%})"
            )
            sql_query = self.sql_generator.generate(
                template_match=template_match,
                entities=sql_input.entities,
                query=sql_input.normalized_query,
            )
        else:
            # Stage 2B: LLM Fallback
            logger.info(
                f"  ⚠️  Best match below threshold: {template_match.confidence:.2%} < {self.config.min_confidence:.2%}"
            )

            if not self.config.enable_llm_fallback:
                return SQLAgentOutput(
                    status="no_match",
                    error_message=f"No template match found (confidence: {template_match.confidence:.2%})",
                    error_type="NO_TEMPLATE_MATCH",
                )

            logger.info("  🔄 Falling back to LLM SQL generation...")
            print(f"⚠️  Template confidence too low: {template_match.confidence:.2%}")
            print("🔄 Using LLM fallback to generate SQL...")

            # Convert entities to list format for LLM service
            entity_list = []
            for entity_type, values in sql_input.entities.items():
                for value in values:
                    entity_list.append({"text": value, "label": entity_type})

            # Call LLM fallback service
            fallback_result = await llm_fallback_service.generate_sql(
                query=sql_input.query,
                entities=entity_list,
                intent=sql_input.intent or "unknown",
            )

            # Check if query was out of scope
            if fallback_result.get("error") == "out_of_scope":
                logger.info(
                    f"  ❌ Query out of scope: {fallback_result.get('explanation')}"
                )
                print(f"❌ Query rejected: {fallback_result.get('explanation')}")

                return SQLAgentOutput(
                    status="error",
                    error_message=fallback_result.get(
                        "explanation",
                        "Query is outside the scope of pharmaceutical revenue data",
                    ),
                    error_type="OUT_OF_SCOPE",
                    results={
                        "columns": [],
                        "rows": [],
                        "total_rows": 0,
                        "truncated": False,
                    },
                    recommendations=[
                        fallback_result.get(
                            "suggestion",
                            "I can help you analyze pharmaceutical brand revenue, sales trends, discount analysis, and performance comparisons.",
                        )
                    ],
                )

            # Check if SQL generation failed
            if not fallback_result.get("sql_query"):
                logger.error(
                    f"  ❌ LLM SQL generation failed: {fallback_result.get('explanation')}"
                )
                print(f"❌ SQL generation failed: {fallback_result.get('explanation')}")

                return SQLAgentOutput(
                    status="error",
                    error_message=fallback_result.get(
                        "explanation", "Could not generate SQL query for this request"
                    ),
                    error_type="SQL_GENERATION_FAILED",
                    results={
                        "columns": [],
                        "rows": [],
                        "total_rows": 0,
                        "truncated": False,
                    },
                )

            # LLM successfully generated SQL
            sql_query = fallback_result["sql_query"]
            llm_fallback_used = True
            llm_fallback_explanation = fallback_result.get(
                "explanation", "SQL generated by LLM"
            )

            logger.info(
                f"  ✅ LLM generated SQL (confidence: {fallback_result.get('confidence', 0.7):.2%})"
            )
            print(
                f"✅ LLM generated SQL (confidence: {fallback_result.get('confidence', 0.7):.2%})"
            )

            # Log warnings if any
            if fallback_result.get("warnings"):
                for warning in fallback_result["warnings"]:
                    logger.warning(f"  ⚠️  {warning}")
                    print(f"   ⚠️  {warning}")

            # Update template_match to reflect LLM fallback
            template_match = TemplateMatch(
                template_id="llm_fallback",
                confidence=fallback_result.get("confidence", 0.7),
                similarity_score=0.0,  # No vector similarity for LLM fallback
                intent_score=1.0,  # Intent is clear (use LLM)
                entity_score=1.0,  # Accept provided entities
                method="llm_fallback",
                matched_entities=sql_input.entities,
                missing_entities=[],
            )

        # Stage 3: SQL Validation
        logger.info("  ✓ Stage 3: SQL Validation...")
        validation = self.sql_generator.validate(sql_query)

        if not validation.is_valid:
            logger.error(f"  ❌ SQL validation failed: {'; '.join(validation.errors)}")
            return SQLAgentOutput(
                status="error",
                sql_query=sql_query,
                validation=validation,
                error_message=f"SQL validation failed: {'; '.join(validation.errors)}",
                error_type="VALIDATION_ERROR",
            )

        # Stage 4: SQL Execution
        logger.info("  ⚡ Stage 4: SQL Execution...")
        print(f"⚡ Executing SQL query...")

        execution_result = self.sql_executor.execute(
            sql_query=sql_query, template_id=template_match.template_id
        )

        if not execution_result["success"]:
            logger.error(
                f"  ❌ Query execution failed: {execution_result.get('error_message')}"
            )
            print(f"❌ Execution failed: {execution_result.get('error_message')}")

            return SQLAgentOutput(
                status="error",
                sql_query=sql_query,
                template_match=template_match,
                validation=validation,
                error_message=execution_result.get(
                    "error_message", "Query execution failed"
                ),
                error_type="EXECUTION_ERROR",
            )

        # Stage 5: Result Enhancement
        logger.info("  ✨ Stage 5: Result Enhancement...")
        enhancement = self.enhancer.enhance(
            results=execution_result,
            query=sql_input.query,
            template_match=template_match,
        )

        # Calculate total time
        total_time_sec = round((datetime.utcnow() - pipeline_start_time).total_seconds(), 1)

        total_time_ms = int(total_time_sec * 1000)

        logger.info(
            f"  📊 Results: {execution_result['row_count']} rows, {len(execution_result['columns'])} columns"
        )
        print(
            f"📊 Results: {execution_result['row_count']} rows, {len(execution_result['columns'])} columns"
        )

        # Stage 6: AUTO-LEARNING - Save successful LLM-generated queries as candidates
        if (
            llm_fallback_used
            and execution_result["success"]
            and execution_result["row_count"] > 0
            and self._has_useful_data(execution_result)
        ):
            try:
                logger.info("  💾 Stage 6: Auto-Learning (saving candidate)...")
                print("💾 Auto-learning: Saving query as template candidate...")

                store = CandidateStore()
                candidate_id = store.add_candidate(
                    query=sql_input.query,
                    generated_sql=sql_query,
                    intent=sql_input.intent or "unknown",
                    entities=sql_input.entities,
                    execution_metrics={
                        "row_count": execution_result["row_count"],
                        "execution_time_ms": total_time_ms,
                        "columns": execution_result["columns"],
                        "truncated": execution_result.get("truncated", False),
                        "llm_confidence": template_match.confidence,
                        "llm_explanation": llm_fallback_explanation,
                    },
                    natural_language_summary=llm_fallback_explanation
                    or f"LLM-generated query for: {sql_input.query[:100]}",
                )
                logger.info(f"  ✅ Saved LLM candidate for review: {candidate_id}")
                print(f"✅ Candidate saved: {candidate_id} (review at /review)")
            except Exception as e:
                # Don't fail the whole pipeline if candidate storage fails
                logger.error(f"  ⚠️  Failed to save candidate: {e}")
                print(f"⚠️  Auto-learning failed: {e}")

        # Build successful output
        return SQLAgentOutput(
            status="success",
            sql_query=sql_query,
            template_match=template_match,
            validation=validation,
            results={
                "columns": execution_result["columns"],
                "rows": execution_result["data"],
                "total_rows": execution_result["row_count"],
                "truncated": execution_result.get("truncated", False),
            },
            insights=enhancement.get("insights", []),
            recommendations=enhancement.get("recommendations", []),
            data_quality_notes=enhancement.get("data_quality_notes", []),
            execution_metadata=ExecutionMetadata(
                execution_time_ms=total_time_ms,
                rows_returned=execution_result["row_count"],
                columns=execution_result["columns"],
                truncated=execution_result.get("truncated", False),
                auto_fixed=execution_result.get("auto_fixed", False),
                fix_applied=execution_result.get("fix_applied"),
                generation_method="llm_fallback" if llm_fallback_used else "template",
                llm_explanation=llm_fallback_explanation,
            ),
        )

    def _create_state_update(
        self, sql_output: SQLAgentOutput, current_state: AgentState
    ) -> Dict[str, Any]:
        """Create immutable state update from SQL output"""
        # Get current tool outputs or create new dict
        tool_outputs = getattr(current_state, "tool_outputs", None) or {}

        # Add SQL output to tool outputs
        updated_tool_outputs = {**tool_outputs, "sql": sql_output.dict()}

        # Determine agent status
        if sql_output.status == "success":
            agent_status = AgentStatus.SUCCESS
        elif sql_output.status == "error":
            agent_status = AgentStatus.FAILURE
        else:
            # No template match - still mark as success if we got here
            agent_status = AgentStatus.SUCCESS

        # Return state update dict
        return {
            "tool_outputs": updated_tool_outputs,
            "agent_status": agent_status,
        }

    def _create_error_state_update(
        self, error_message: str, current_state: AgentState
    ) -> Dict[str, Any]:
        """Create state update for error cases"""
        sql_output = SQLAgentOutput(
            status="error", error_message=error_message, error_type="AGENT_ERROR"
        )

        tool_outputs = getattr(current_state, "tool_outputs", None) or {}

        return {
            "tool_outputs": {**tool_outputs, "sql": sql_output.dict()},
            "agent_status": AgentStatus.FAILURE,
        }


# Factory function following RIAA Prime pattern (MODULE LEVEL - NO INDENTATION)
def create_sql_agent(config: Optional[SQLAgentConfig] = None, **kwargs) -> SQLAgent:
    """
    Factory function to create SQL Agent

    Args:
        config: Optional configuration
        **kwargs: Additional arguments passed to SQLAgent

    Returns:
        Configured SQLAgent instance
    """
    return SQLAgent(config=config, **kwargs)


# LangGraph node function (required interface) (MODULE LEVEL - NO INDENTATION)
async def sql_agent_node(state: AgentState) -> Dict[str, Any]:
    """
    LangGraph node function for SQL Agent

    This is the function that will be added to the LangGraph StateGraph

    Args:
        state: Current AgentState

    Returns:
        Dict with state updates
    """
    agent = create_sql_agent()
    return await agent(state)
