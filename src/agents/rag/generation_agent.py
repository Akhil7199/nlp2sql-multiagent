"""
RAG Generation Agent
====================

Responsible for synthesizing the final answer using the retrieved chunks.
"""

from typing import Dict, Any, List, Optional
import logging
from src.agents.rag.providers import LLMProvider
from src.agents.rag.models import RetrievedChunk

logger = logging.getLogger(__name__)

class GenerationAgent:
    """
    Agent responsible for generating the answer using an LLM.
    """
    
    def __init__(
        self, 
        llm_provider: LLMProvider, 
        system_prompt: Optional[str] = None, 
        default_config: Optional[Dict[str, Any]] = None,
        system_prompt_template: Optional[str] = None,
        **kwargs 
    ):
        self.llm_provider = llm_provider
        
        # Robustly determine the prompt
        self.system_prompt = (
            system_prompt or 
            system_prompt_template or 
            kwargs.get('template') or 
            "You are a helpful AI assistant."
        )
        
        self.default_config = default_config or {}
        
    # FIX: Renamed from 'process' to 'execute' to match Graph Builder expectations
    def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generates an answer based on the query and retrieved chunks.
        """
        logger.info(f"Generating answer for query: '{input_data.get('query', '')[:50]}...'")
        
        query = input_data.get("query")
        chunks: List[RetrievedChunk] = input_data.get("chunks", [])
        
        if not query:
            raise ValueError("Query is required for generation")
            
        # 1. Prepare Context String
        context_parts = []
        for chunk in chunks:
            source = getattr(chunk, 'source', 'Unknown Source')
            text = getattr(chunk, 'text', '')
            context_parts.append(f"Source: {source}\nContent: {text}")

        context_text = "\n\n".join(context_parts)
        
        # 2. Prepare Messages for LLM
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": f"Context:\n{context_text}\n\nQuestion: {query}"}
        ]
        
        # 3. Call LLM
        response_text = ""
        try:
            response_text = self.llm_provider.generate(messages)
            
            if not response_text:
                response_text = "I could not generate a response based on the provided context."
                
        except Exception as e:
            logger.error(f"LLM Generation failed: {e}")
            response_text = f"I encountered an error while generating the response: {str(e)}"

        # 4. Calculate Confidence
        confidence = self._calculate_confidence(response_text)
        
        return {
            "response": response_text,
            "confidence": confidence,
            "citations": chunks
        }
    
    def _calculate_confidence(self, response_text: str) -> float:
        """
        Estimates confidence. 
        """
        if not response_text or "I cannot find" in response_text or "I don't know" in response_text:
            return 0.1
        return 0.9