"""
RAG Graph Builder
=================

Orchestrates the internal retrieval -> augmentation -> generation pipeline.
"""

from typing import Dict, Any, List
import logging
from langgraph.graph import StateGraph, END
from src.agents.rag.retriever_agent import RetrieverAgent
from src.agents.rag.augmented_agent import AugmentedAgent
from src.agents.rag.generation_agent import GenerationAgent
from src.agents.state import RAGOutput, RAGFlow, AgentStatus, RAGCitation

logger = logging.getLogger(__name__)

class RAGGraphBuilder:
    """
    Builds the LangGraph workflow for the RAG pipeline.
    """
    
    def __init__(
        self,
        retriever_agent: RetrieverAgent,
        augmented_agent: AugmentedAgent,
        generation_agent: GenerationAgent
    ):
        self.retriever_agent = retriever_agent
        self.augmented_agent = augmented_agent
        self.generation_agent = generation_agent
        self.graph = self._build_graph()
        
    def _build_graph(self):
        workflow = StateGraph(Dict[str, Any])
        
        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("augment", self._augment_node)
        workflow.add_node("generate", self._generate_node)
        
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "augment")
        workflow.add_edge("augment", "generate")
        workflow.add_edge("generate", END)
        
        return workflow.compile()
    
    def run(self, ner_data: Any) -> Dict[str, Any]:
        """
        Executes the RAG pipeline.
        """
        # Convert Pydantic model to dict if needed
        if hasattr(ner_data, "model_dump"):
            input_data = ner_data.model_dump()
        else:
            input_data = ner_data
            
        initial_state = {
            "query": input_data.get("normalized_query") or input_data.get("query"),
            "original_query": input_data.get("original_query"),
            "intent": input_data.get("intent"),
            "context": input_data.get("context"),
            "filters": input_data.get("filters", {}),
            "chunks": [],
            "rag_output": None,
            "top_k": 5 
        }
        
        logger.info(f"Running RAG graph for query: '{initial_state['query'][:50]}...'")
        return self.graph.invoke(initial_state)

    def _retrieve_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        logger.info("Executing retrieval node...")
        try:
            retrieval_result = self.retriever_agent.process(state)
            
            # Robustly extract chunks
            if isinstance(retrieval_result, list):
                chunks = retrieval_result
            elif hasattr(retrieval_result, "chunks"):
                chunks = retrieval_result.chunks
            elif isinstance(retrieval_result, dict) and "chunks" in retrieval_result:
                chunks = retrieval_result["chunks"]
            else:
                chunks = []
                
            logger.info(f"Retrieval completed: {len(chunks)} chunks")
            # IMPORTANT: Return query so it persists to next node
            return {"chunks": chunks, "query": state["query"]}
            
        except Exception as e:
            logger.error(f"Retrieval failed: {e}")
            return {"chunks": [], "error": str(e), "query": state.get("query")}

    def _augment_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        logger.info("Executing augmentation node...")
        try:
            if isinstance(state, tuple):
                state = state[0]
                
            chunks = state.get("chunks", [])
            query = state.get("query", "")
            
            logger.info(f"Augmentation completed: {len(chunks)} chunks")
            
            # FIX: Explicitly return the query to keep it alive
            return {
                "chunks": chunks, 
                "query": query  # <--- CRITICAL FIX
            }
            
        except Exception as e:
            logger.error(f"Augmentation failed: {e}")
            return {"chunks": [], "error": str(e), "query": state.get("query")}

    def _generate_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        logger.info("Executing generation node...")
        try:
            if isinstance(state, tuple):
                state = state[0]
            
            # Debug log to verify query existence
            if not state.get("query"):
                logger.error(f"Generate Node received state missing query: {state.keys()}")

            if "error" in state and state["error"]:
                raise ValueError(f"Previous step failed: {state['error']}")

            # Execute generation
            result = self.generation_agent.execute(state)
            
            # Construct final output
            citations = []
            if "citations" in result:
                for c in result["citations"]:
                    citations.append(RAGCitation(
                        source=getattr(c, "source", "Unknown"),
                        chunk_id=getattr(c, "chunk_id", "0"),
                        text=getattr(c, "text", ""),
                        score=getattr(c, "score", 0.0)
                    ))

            final_output = RAGOutput(
                rag_flow=RAGFlow(
                    status=AgentStatus.SUCCESS,
                    response=result["response"],
                    citations=citations
                )
            )
            
            return {"rag_output": final_output}
            
        except Exception as e:
            logger.error(f"Error in generate node: {e}")
            failure_output = RAGOutput(
                rag_flow=RAGFlow(
                    status=AgentStatus.FAILURE,
                    response=f"Error: {str(e)}",
                    citations=[]
                )
            )
            return {"rag_output": failure_output}