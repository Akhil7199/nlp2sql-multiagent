import logging
import time
import os
from src.core.llm import llm_client
from src.utils.json_parser import clean_and_parse_json
from src.agents.supervisor.prompts.prompts import SUPERVISOR_SYSTEM_PROMPT
from src.agents.state import (
    AgentState,
    OrchestratorPlan,
    PlanStep,
    AgentStatus,
    ExecutionMode,
)

logger = logging.getLogger(__name__)

class SupervisorAgent:
    def __init__(self):
        self.system_prompt = SUPERVISOR_SYSTEM_PROMPT

    async def execute(self, state: AgentState) -> AgentState:
        """
        Analyzes the NER data and generates an intelligent execution plan 
        based on Business Intent and Context.
        """
        start_time = time.time()
        logger.info(f"Supervisor: Analyzing Plan for Session {state.session_id}")

        # Safety Check: Ensure NER data exists before planning
        if not state.ner_data or state.ner_data.status != AgentStatus.SUCCESS:
            state.error_message = "Supervisor Failed: NER Data is missing or failed."
            state.status = AgentStatus.FAILURE
            return state

        # 1. Prepare Narrative Context for the LLM Brain
        # This provides the LLM with the 'intent' (e.g., summary vs revenue) 
        # to decide between RAG and SQL.
        analysis_summary = (
            f"User Query: '{state.query}'\n"
            f"NORMALIZED QUERY: '{state.ner_data.normalized_query}'\n"
            f"Business Intent: {state.ner_data.intent}\n"
            f"Context & Scope: {state.ner_data.context}\n"
            f"Extracted Entities: {[e.text for e in state.ner_data.entities]}"
        )

        try:
            # 2. Call LLM to generate the plan
            response = await llm_client.get_response(
                system_prompt=self.system_prompt,
                user_query=analysis_summary,
                temperature=float(os.getenv("TEMPERATURE", 1.0)),
            )

            # 3. Parse JSON Response
            plan_json = clean_and_parse_json(response)
            if not plan_json:
                raise ValueError("Empty or invalid JSON response from Supervisor LLM")

            # 4. Map to Pydantic PlanSteps (Modular & Robust)
            plan_steps = []
            for step in plan_json.get("plan", []):
                # We handle various naming conventions from the LLM (input vs task)
                raw_input = (
                    step.get("input")
                    or step.get("input_task")
                    or step.get("task")
                    or step.get("instruction")
                    or state.query # Fallback to original query
                )

                plan_steps.append(
                    PlanStep(
                        step_id=step.get("step_id", f"step_{len(plan_steps) + 1}"),
                        agent=step.get("agent", "UNKNOWN_AGENT"),
                        datasource=step.get("datasource", "trino"),
                        input=raw_input,
                        dependency=step.get("dependency"),
                    )
                )

            # 5. Determine Execution Mode (Single, Parallel, or Sequential)
            raw_mode = str(plan_json.get("execution_mode", "Single")).capitalize()
            try:
                exec_mode = ExecutionMode(raw_mode)
            except ValueError:
                # Fuzzy matching logic for robustness
                if "parallel" in raw_mode.lower():
                    exec_mode = ExecutionMode.PARALLEL
                elif "sequential" in raw_mode.lower():
                    exec_mode = ExecutionMode.SEQUENTIAL
                else:
                    exec_mode = ExecutionMode.SINGLE

            # 6. Update Global State with the Dynamic Plan
            # NO MORE HARDCODED OVERRIDES: The LLM now chooses RAG or SQL based on routing_logic.py
            state.orchestrator_plan = OrchestratorPlan(
                agent_decision=plan_json.get("agent_decision", "Proceeding with plan"),
                execution_mode=exec_mode,
                reasoning=plan_json.get("reasoning", ""),
                plan=plan_steps,
            )

            end_time = time.time()
            logger.info(
                f"Supervisor Plan Created: {exec_mode} | Steps: {len(plan_steps)} | Duration: {end_time - start_time:.2f}s"
            )

            return state

        except Exception as e:
            logger.error(f"Supervisor Error: {e}", exc_info=True)
            state.status = AgentStatus.FAILURE
            state.error_message = f"Supervisor Error: {str(e)}"
            return state

# Singleton instance
supervisor_agent = SupervisorAgent()