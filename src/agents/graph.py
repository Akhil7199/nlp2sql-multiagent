import time
from datetime import datetime
import logging
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from src.agents.state import AgentState, RAGOutput, RAGFlow, AgentStatus, AgentAction
from src.agents.rag.loader import rag_backend
from src.agents.ner.extractor import ner_agent
from src.agents.supervisor.agent import supervisor_agent
from src.agents.enums import ExecutionMode
from src.agents.sql.agent import sql_agent_node
from src.agents.response_builder.synthesis import response_builder
from src.core.logger import AgentLogger


logger = logging.getLogger(__name__)

# --- MEMORY PERSISTENCE ---
# This instance will store the state for every 'thread_id' (session_id)
memory = MemorySaver()

# --- HELPER FOR JOURNEY LOGGING ---
def log_agent_action(agent_name: str, action: str, start_time: float):
    # Calculate latency in seconds with 1 decimal
    latency_sec = round(time.time() - start_time, 1)
    timestamp = datetime.now().strftime("%H:%M:%S")
    logger.info(f"[{timestamp}] 🤖 {agent_name} | Action: {action} | Latency: {latency_sec}s")

# --- NODE EXECUTORS ---

async def run_ner_node(state: AgentState) -> AgentState:
    start_time = time.time()
    logger.info("--- 🟢 NODE: NER Agent ---")
    AgentLogger.log_event(state.session_id, "NER_AGENT", "START", {"query": state.query})
    """Executes the NER extraction."""
    try:
        state = await ner_agent.execute(state)
        AgentLogger.log_event(state.session_id, "NER_AGENT", "SUCCESS", {
            "intent": state.ner_data.intent,
            "latency_sec": round(time.time() - start_time, 1) # Note the 1 decimal sec
        })
        return state
    except Exception as e:
        AgentLogger.log_error(state.session_id, "NER_AGENT", e)
        raise e


async def run_supervisor_node(state: AgentState) -> AgentState:
    start_time = time.time()
    """Executes the Supervisor planning."""
    logger.info("--- 🔵 NODE: Supervisor Agent ---")
    state = await supervisor_agent.execute(state)

    mode = state.orchestrator_plan.execution_mode if state.orchestrator_plan else "Unknown"
    log_agent_action("Supervisor Agent", f"Strategic plan created (Mode: {mode})", start_time)
    return state



async def run_rag_node(state: AgentState) -> dict:
    """
    Executes the RAG Agent using 'Contextual Retrieval' strategy.
    
    This node performs three key steps:
    1. Query Augmentation: Merges Business Intent, Context, and the User Query 
       into a 'Rich Query' to improve Vector DB semantic matching.
    2. Execution: Triggers the asynchronous RAG backend to retrieve contract 
       chunks, augment them with metadata, and generate a grounded response.
    3. State Update: Returns the result as a partial state dictionary to 
       ensure thread-safety and proper metadata persistence for the UI.
    
    Args:
        state (AgentState): The current graph state containing NER data and query history.
        
    Returns:
        dict: A partial state update containing the 'rag_output' and 'status'.
    """
    # Use perf_counter for high-resolution latency measurement (benchmarking best practice)
    start_time = time.perf_counter()
    logger.info("--- 🟠 NODE: RAG Agent ---")
    
    try:
        # 1. Construct Rich Contextual Query
        # We prioritize the normalized_query from NER but fallback to raw query
        base_query = state.ner_data.normalized_query or state.query
        intent = state.ner_data.intent
        context = state.ner_data.context

        # Format: "INTENT: <goal> | CONTEXT: <constraints> | QUERY: <question>"
        # This structure helps the embedding model focus on pharma-specific nuances.
        rich_query = f"INTENT: {intent} | CONTEXT: {context} | QUERY: {base_query}"
        logger.info(f"Contextual Retrieval Query generated for {state.session_id}")

        # 2. Prepare Payload for RAG Backend
        # We pass structured entities to allow the backend to perform metadata filtering 
        # (e.g., filtering by PBM or Contract Date).
        rag_input = {
            "normalized_query": rich_query,  
            "original_query": state.query,
            "intent": intent,
            "context": context,
            "entities": [e.model_dump() for e in state.ner_data.entities],
        }

        # 3. Execute Asynchronous RAG Pipeline (Retrieve -> Augment -> Generate)
        # Note: If your rag_backend.process is synchronous, wrap it in run_in_executor 
        # or await if it's already async.
        output_object = rag_backend.process(rag_input)

        if isinstance(output_object, dict):
            output_object = RAGOutput(**output_object)

        # 4. Success Logging & Latency Tracking
        latency_sec = round(time.perf_counter() - start_time, 1)
        
        if output_object.rag_flow.status == AgentStatus.SUCCESS:
            num_chunks = len(output_object.rag_flow.citations)
            logger.info(f"✅ RAG Success: Retrieved {num_chunks} chunks in {latency_sec}s")
        
        # 5. Return Partial State Update
        # Returning a dictionary is the standard LangGraph way to update the state 
        # without mutating the input object directly.
        return {
            "rag_output": output_object,
            "status": AgentStatus.SUCCESS
        }

    except Exception as e:
        logger.error(f"❌ CRITICAL RAG NODE ERROR: {str(e)}", exc_info=True)
        
        # Graceful Failure: Return an error object so the Synthesis node can 
        # inform the user instead of crashing the entire graph.
        error_output = RAGOutput(
            rag_flow=RAGFlow(
                status=AgentStatus.FAILURE,
                response=f"I encountered a technical error while searching the contracts: {str(e)}",
                citations=[]
            )
        )
        return {
            "rag_output": error_output,
            "status": AgentStatus.FAILURE
        }


async def run_sql_node(state: AgentState) -> dict:
    """
    Executes the SQL Agent using NLP2SQL v2.0 with template matching.

    Strategy:
    1. Use NER data (intent, entities) for template matching
    2. Match against 18+ pre-built SQL templates
    3. Generate SQL using template or LLM fallback
    4. Execute against Starburst Galaxy (Trino)
    5. Generate insights and recommendations
    """
    start_time = time.time()
    logger.info("--- 🟣 NODE: SQL Agent ---")
    try:
        # Execute SQL Agent logic once
        state_update = await sql_agent_node(state)
        log_agent_action("SQL Agent", "Executed Trino query", start_time)
        return state_update
    except Exception as e:
        logger.error(f"❌ SQL Agent Node Crash: {e}", exc_info=True)
        
        # FIX: Must use AgentStatus.FAILURE (Enum) not the string "error"
        return {
            "tool_outputs": {"sql": {"status": "error", "error_message": str(e)}},
            "status": AgentStatus.FAILURE
        }



def run_synthesis_node(state: AgentState) -> AgentState:
    """
    POC STREAMING PREP:
    We don't call the LLM here anymore to save latency for the stream.
    We just mark the graph as successful.
    """
    logger.info("--- 📝 NODE: Synthesis Prep (Graph Ending) ---")
    state.status = AgentStatus.SUCCESS
    # We don't log latency here because the "Response" hasn't actually streamed yet
    return state


# --- ROUTING LOGIC ---


def route_after_supervisor(state: AgentState):
    """
    Decides where to go after the Supervisor runs.
    Reads the 'execution_mode' and 'plan' from the state.
    """
    plan = state.orchestrator_plan

    if not plan or not plan.plan:
        logger.warning("No plan found. Ending.")
        return "synthesis"

    # Identify the next step that hasn't been completed yet
    completed_rag = state.rag_output is not None
    completed_sql = "sql" in (state.tool_outputs or {})

    # Get the first step's agent
    for step in plan.plan:
        if step.agent == "RAG_AGENT" and not completed_rag:
            return "rag_agent"
        if step.agent == "SQL_AGENT" and not completed_sql:
            return "sql_agent"
            
    return "synthesis"

def route_back_to_supervisor(state: AgentState):
    """
    Enterprise Loop: Always go back to Supervisor to check if 
    the plan needs adjustment based on new data.
    """
    plan = state.orchestrator_plan
    
    # If we are in Sequential mode and just finished a step, go back to Supervisor
    if plan.execution_mode == ExecutionMode.SEQUENTIAL:
        # Check if there are still steps left to execute
        completed_count = 0
        if state.rag_output: completed_count += 1
        if "sql" in (state.tool_outputs or {}): completed_count += 1
        
        if completed_count < len(plan.plan):
            logger.info("🔄 Sequential step complete. Returning to Supervisor for re-evaluation.")
            return "supervisor"
            
    return "synthesis"

def create_app():
    """
    Create and compile the LangGraph application with Memory persistence.
    """
    workflow = StateGraph(AgentState)

    # 1. Add Nodes
    workflow.add_node("ner", run_ner_node)
    workflow.add_node("supervisor", run_supervisor_node)
    workflow.add_node("rag_agent", run_rag_node)
    workflow.add_node("sql_agent", run_sql_node)
    workflow.add_node("synthesis", run_synthesis_node)

    # 2. Add Standard Edges
    workflow.set_entry_point("ner")
    workflow.add_edge("ner", "supervisor")

    # Supervisor decides which tool to trigger 
    workflow.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {"rag_agent": "rag_agent", "sql_agent": "sql_agent", "synthesis": "synthesis"}
    )

    # TOOLS loop back to Supervisor for Enterprise-level re-evaluation 
    workflow.add_conditional_edges(
        "rag_agent",
        route_back_to_supervisor,
        {"supervisor": "supervisor", "synthesis": "synthesis"}
    )

    workflow.add_conditional_edges(
        "sql_agent",
        route_back_to_supervisor,
        {"supervisor": "supervisor", "synthesis": "synthesis"}
    )

    # 4. Connect Tools to End (For now)
    workflow.add_edge("synthesis", END)

    # 5. Compile
    return workflow.compile(checkpointer=memory)


# Create default app instance for backward compatibility
app = create_app()
