"""
RAG Response Formatter
=====================

Formats RAG pipeline output to match the expected system response structure.
Converts RAGPipelineState to RAGOutput format.
"""

from typing import Dict, Any, Optional
import logging
from src.agents.rag.models import RAGPipelineState, GenerationResult
from src.agents.state import RAGOutput, RAGFlow, RAGCitation
from src.agents.enums import AgentStatus

logger = logging.getLogger(__name__)


class RAGResponseFormatter:
    """
    Formats RAG pipeline results into the expected system response format.
    """
    
    @staticmethod
    def format_response(pipeline_state: RAGPipelineState) -> RAGOutput:
        """
        Format RAG pipeline state to RAGOutput format.
        
        Args:
            pipeline_state: RAGPipelineState from the pipeline
            
        Returns:
            RAGOutput formatted for system integration
        """
        if pipeline_state.status != AgentStatus.SUCCESS:
            return RAGResponseFormatter._format_error_response(pipeline_state)
        
        # Extract answer and citations from generation result
        answer_text = ""
        citations = []
        
        if pipeline_state.generation_result:
            gen_result = pipeline_state.generation_result
            answer_text = gen_result.answer.answer
            
            # Convert citations to RAGCitation format
            for citation_source in gen_result.answer.citations:
                citation = RAGCitation(
                    source=citation_source,
                    chunk_id="",  # Will be populated if available
                    text=None,
                    score=None
                )
                citations.append(citation)
            
            # Also extract citations from retrieved chunks if available
            if pipeline_state.retrieval_result:
                for chunk in pipeline_state.retrieval_result.chunks:
                    if chunk.source and chunk.source not in [c.source for c in citations]:
                        citation = RAGCitation(
                            source=chunk.source,
                            chunk_id=chunk.chunk_id,
                            text=chunk.text[:200] if len(chunk.text) > 200 else chunk.text,
                            score=chunk.score
                        )
                        citations.append(citation)
        
        # Create RAGFlow
        rag_flow = RAGFlow(
            status=pipeline_state.status,
            response=answer_text,
            citations=citations
        )
        
        # Create RAGOutput
        rag_output = RAGOutput(rag_flow=rag_flow)
        
        logger.debug(f"Formatted RAG response: {len(answer_text)} chars, {len(citations)} citations")
        
        return rag_output
    
    @staticmethod
    def _format_error_response(pipeline_state: RAGPipelineState) -> RAGOutput:
        """
        Format error response.
        
        Args:
            pipeline_state: RAGPipelineState with error
            
        Returns:
            RAGOutput with error status
        """
        error_message = pipeline_state.error_message or "Unknown error occurred"
        
        rag_flow = RAGFlow(
            status=AgentStatus.FAILURE,
            response=f"Error: {error_message}",
            citations=[]
        )
        
        return RAGOutput(rag_flow=rag_flow)
    
    @staticmethod
    def format_to_dict(pipeline_state: RAGPipelineState) -> Dict[str, Any]:
        """
        Format RAG pipeline state to dictionary format.
        
        Args:
            pipeline_state: RAGPipelineState from the pipeline
            
        Returns:
            Dictionary representation of the response
        """
        rag_output = RAGResponseFormatter.format_response(pipeline_state)
        
        return {
            "rag_output": {
                "rag_flow": {
                    "status": rag_output.rag_flow.status.value,
                    "response": rag_output.rag_flow.response,
                    "citations": [
                        {
                            "source": cit.source,
                            "chunk_id": cit.chunk_id,
                            "text": cit.text,
                            "score": cit.score
                        }
                        for cit in rag_output.rag_flow.citations
                    ]
                }
            },
            "metadata": {
                "query": pipeline_state.query,
                "intent": pipeline_state.intent,
                "retrieval_chunks": pipeline_state.retrieval_result.total_chunks if pipeline_state.retrieval_result else 0,
                "model_used": pipeline_state.generation_result.model_used if pipeline_state.generation_result else None,
                "tokens_used": pipeline_state.generation_result.tokens_used if pipeline_state.generation_result else None
            }
        }
    
    @staticmethod
    def extract_answer_text(pipeline_state: RAGPipelineState) -> str:
        """
        Extract just the answer text from pipeline state.
        
        Args:
            pipeline_state: RAGPipelineState from the pipeline
            
        Returns:
            Answer text string
        """
        if pipeline_state.generation_result:
            return pipeline_state.generation_result.answer.answer
        return ""
    
    @staticmethod
    def extract_citations(pipeline_state: RAGPipelineState) -> list[Dict[str, Any]]:
        """
        Extract citations from pipeline state.
        
        Args:
            pipeline_state: RAGPipelineState from the pipeline
            
        Returns:
            List of citation dictionaries
        """
        citations = []
        
        if pipeline_state.generation_result:
            for citation_source in pipeline_state.generation_result.answer.citations:
                citations.append({
                    "source": citation_source,
                    "type": "document"
                })
        
        if pipeline_state.retrieval_result:
            for chunk in pipeline_state.retrieval_result.chunks:
                citations.append({
                    "source": chunk.source,
                    "chunk_id": chunk.chunk_id,
                    "score": chunk.score,
                    "type": "chunk"
                })
        
        return citations

