import uuid
import logging
import json
import time
import asyncio
from typing import Optional, List, Dict, Any
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from decimal import Decimal

# RIAA Prime Imports
from src.agents.graph import app as graph_app
from src.agents.state import AgentState, AgentStatus
from src.agents.response_builder.synthesis import response_builder

# Initialize Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def custom_serializer(obj):
    """JSON serializer for objects not serializable by default json code"""
    if isinstance(obj, Decimal):
        return float(obj)
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "value") and hasattr(obj, "__dict__"):  # For Enums
        return str(obj.value)
    return str(obj)


app = FastAPI(
    title="RIAA Prime POC Engine",
    description="Unified API for Pharma Contract RAG and Revenue SQL",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    query: str
    user_id: Optional[str] = "web_user"
    session_id: Optional[str] = None


@app.post("/api/query")
async def execute_query(request: QueryRequest):
    """
    Primary API for Frontend:
    Executes the Journey: NER -> Supervisor -> [RAG/SQL] -> Synthesis
    """

    async def event_generator():
        # 1. IMMEDIATE CONNECTION SIGNAL
        yield f"data: {json.dumps({'type': 'connection_established'})}\n\n"

        start_time = time.time()
        session_id = request.session_id or str(uuid.uuid4())[:8]

        # 2. INITIALIZE SAFE DEFAULTS (Prevents UnboundLocalError and ensures frontend structure)
        journey_steps = ["NER Agent", "Supervisor Agent"]
        citations = []
        metadata = {}
        sql_query = "AGENT_NOT_TRIGGERED"
        rows = []
        cols = []
        total_rows = 0

        config = {"configurable": {"thread_id": session_id}}

        try:
            initial_state = AgentState(
                session_id=session_id,
                user_id=request.user_id,
                message_uuid=str(uuid.uuid4()),
                query=request.query,
                input_data={"query": request.query},
                status=AgentStatus.PENDING,
            )

            logger.info(f"--- 🔷 Executing Graph (Session: {session_id}) ---")

            # 3. AWAIT THE GRAPH EXECUTION
            final_state = await graph_app.ainvoke(initial_state, config=config)

            # 4. CAPTURE DATA FROM FINAL STATE
            execution_time_ms = (time.time() - start_time) * 1000

            # Extract Plan & Journey
            plan = final_state.get("orchestrator_plan")
            if plan and hasattr(plan, "plan"):
                journey_steps.extend([step.agent for step in plan.plan])
            journey_steps.append("Synthesis Agent")

            # Extract SQL Data Safely (from tool_outputs)
            tool_outputs = final_state.get("tool_outputs") or {}
            sql_data = tool_outputs.get("sql") or {}
            results_data = sql_data.get("results") or {}

            rows = results_data.get("rows") or []
            cols = results_data.get("columns") or []
            total_rows = results_data.get("total_rows") or len(rows)
            sql_query = sql_data.get("sql_query", "No Query Generated")

            # Extract RAG Data & Citations Safely
            rag_out = final_state.get("rag_output")
            if rag_out:
                rag_flow = getattr(rag_out, "rag_flow", None) or rag_out.get("rag_flow")
                if rag_flow:
                    raw_citations = getattr(rag_flow, "citations", []) or rag_flow.get(
                        "citations", []
                    )
                    for c in raw_citations:
                        # Convert Pydantic Citation models to serializable dicts
                        citations.append(
                            c.model_dump() if hasattr(c, "model_dump") else c
                        )

            ner_data = final_state.get("ner_data")

            # 5. CONSTRUCT FINAL METADATA (Frontend Standard Structure)
            metadata_payload = {
                "type": "metadata",
                "status": "Success",
                "session_id": session_id,
                "latency_ms": round(execution_time_ms, 2),
                "journey": journey_steps,
                "payload": {
                    "intent": ner_data.intent if ner_data else "General Inquiry",
                    "data": {
                        "columns": cols,
                        "rows": rows[
                            :50
                        ],  # Limit preview to 50 rows for stream performance
                        "total_rows": total_rows,
                        "sql_query": sql_query,
                    },
                    "citations": citations,
                    "insights": sql_data.get("insights", []),
                    "recommendations": sql_data.get("recommendations", []),
                    "execution_mode": str(plan.execution_mode) if plan else "Single",
                    "reasoning": plan.reasoning if plan else "Standard processing",
                },
            }

            # 6. YIELD METADATA CHUNK (First)
            yield f"data: {json.dumps(metadata_payload, default=custom_serializer)}\n\n"

            # 7. YIELD NARRATIVE STREAM (Second)
            yield f"data: {json.dumps({'type': 'start_stream'})}\n\n"
            async for chunk in response_builder.synthesize_stream(final_state):
                yield f"data: {json.dumps({'type': 'content', 'delta': chunk})}\n\n"
            yield f"data: {json.dumps({'type': 'end_stream'})}\n\n"

        except Exception as e:
            logger.error(f"❌ STREAM ERROR: {str(e)}", exc_info=True)
            error_payload = {
                "type": "error",
                "status": "Error",
                "message": "A system error occurred during analysis.",
                "error_details": str(e),
            }
            yield f"data: {json.dumps(error_payload)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/health")
async def health():
    return {"status": "active", "version": "2.0.0"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
