"""
RAG Input Parser
================

Parses NER data structure to extract inputs for RAG pipeline.
"""

from typing import Dict, Any, List, Optional
import logging
from src.agents.state import NERData, Entity

logger = logging.getLogger(__name__)


class RAGInputParser:
    """
    Parser for extracting RAG pipeline inputs from NER data structure.
    """
    
    @staticmethod
    def parse_ner_data(ner_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Parse NER data structure to extract RAG pipeline inputs.
        
        Args:
            ner_data: Dictionary containing NER data with:
                - normalized_query: str
                - original_query: str
                - intent: str or List[str]
                - context: str (optional)
                - entities: List[Entity]
        
        Returns:
            Dictionary with:
                - query: str (normalized_query for retrieval)
                - original_query: str
                - intent: List[str]
                - context: Dict[str, Any] (includes entities and context string)
        """
        if not isinstance(ner_data, dict):
            raise ValueError("ner_data must be a dictionary")
        
        # Extract normalized_query (primary query for retrieval)
        normalized_query = ner_data.get("normalized_query")
        if not normalized_query:
            raise ValueError("normalized_query is required in ner_data")
        
        # Extract original_query
        original_query = ner_data.get("original_query", normalized_query)
        
        # Extract intent (can be string or list)
        intent_raw = ner_data.get("intent", [])
        if isinstance(intent_raw, str):
            # If intent is a string, convert to list
            intent = [intent_raw]
        elif isinstance(intent_raw, list):
            intent = intent_raw
        else:
            intent = []
        
        # Extract context string
        context_string = ner_data.get("context", "")
        
        # Extract entities
        entities = ner_data.get("entities", [])
        
        # Build context dictionary
        context = {
            "original_query": original_query,
            "context_string": context_string,
            "entities": entities,
            "reasoning": ner_data.get("reasoning")
        }
        
        # Extract entity text for filtering if needed
        entity_texts = []
        if entities:
            for entity in entities:
                if isinstance(entity, dict):
                    entity_texts.append(entity.get("text", ""))
                elif hasattr(entity, "text"):
                    entity_texts.append(entity.text)
        
        if entity_texts:
            context["entity_texts"] = entity_texts
        
        logger.debug(
            f"Parsed NER data: query='{normalized_query[:50]}...', "
            f"intent={len(intent)} items, entities={len(entities)}"
        )
        
        return {
            "query": normalized_query,
            "original_query": original_query,
            "intent": intent,
            "context": context
        }
    
    @staticmethod
    def parse_from_agent_state(agent_state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Parse RAG inputs from AgentState structure.
        
        Args:
            agent_state: AgentState dictionary containing ner_data
        
        Returns:
            Dictionary with RAG pipeline inputs
        """
        ner_data = agent_state.get("ner_data")
        if not ner_data:
            raise ValueError("ner_data is required in agent_state")
        
        return RAGInputParser.parse_ner_data(ner_data)
    
    @staticmethod
    def build_filters_from_entities(entities: List[Any]) -> Optional[Dict[str, Any]]:
        """
        Build filter dictionary from entities for vector store filtering.
        
        Args:
            entities: List of Entity objects or dictionaries
        
        Returns:
            Filter dictionary or None
        """
        if not entities:
            return None
        
        filters = {}
        
        for entity in entities:
            if isinstance(entity, dict):
                label = entity.get("label", "")
                text = entity.get("text", "")
                normalized = entity.get("normalized", text)
            else:
                label = getattr(entity, "label", "")
                text = getattr(entity, "text", "")
                normalized = getattr(entity, "normalized", text)
            
            # Map entity labels to filter fields
            if label == "PRODUCT":
                filters["product"] = normalized
            elif label == "ORG":
                filters["organization"] = normalized
            elif label == "BRAND":
                filters["brand"] = normalized
        
        return filters if filters else None

