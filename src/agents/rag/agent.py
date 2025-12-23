"""
RAG Agent
=========

Main RAG agent class with fixed input/output schemas.
"""

from typing import Dict, Any, Optional
import logging
from src.agents.rag.config import RAGAgentSettings, RAGAgentBuilder
from src.agents.rag.schemas import SchemaValidator
from src.agents.rag.graph import RAGGraphBuilder
from src.agents.state import RAGOutput, RAGFlow, AgentStatus

logger = logging.getLogger(__name__)


class RAGAgent:
    """
    Main RAG Agent with fixed input/output schemas.
    """
    
    def __init__(
        self,
        settings: RAGAgentSettings,
        ai_index_provider: Optional[Any] = None,
        embedding_provider: Optional[Any] = None,
        llm_provider: Optional[Any] = None,
        ai_search_provider: Optional[Any] = None
    ):
        if not settings.system_prompt:
            raise ValueError("system_prompt is required")
        if not settings.index_fields:
            raise ValueError("index_fields is required - must define all AI fields")
        if not settings.index_name:
            raise ValueError("index_name is required")
        
        self.settings = settings
        
        if ai_index_provider:
            settings.ai_index_provider = ai_index_provider
        if embedding_provider:
            settings.embedding_provider = embedding_provider
        if llm_provider:
            settings.llm_provider = llm_provider
        if ai_search_provider:
            settings.ai_search_provider = ai_search_provider
        
        self.pipeline: RAGGraphBuilder = RAGAgentBuilder.create_from_settings(settings)
        
        logger.info(
            f"RAGAgent initialized for index '{settings.index_name}' "
            f"with {len(settings.index_fields)} fields"
        )
    
    def process(self, input_data: Dict[str, Any]) -> RAGOutput:
        """
        Process input data and return RAG output.
        """
        # 1. Extract Data
        if "ner_data" in input_data:
            ner_data = input_data["ner_data"]
            if "orchestrator_plan" in input_data:
                plan = input_data.get("orchestrator_plan", {})
                if plan and isinstance(plan, dict):
                    plan_steps = plan.get("plan", [])
                    if plan_steps and len(plan_steps) > 0:
                        datasource = plan_steps[0].get("datasource")
                        if datasource and datasource != self.settings.index_name:
                            logger.info(f"Overriding index name from orchestrator_plan: {datasource}")
                            self.settings.index_name = datasource
        else:
            ner_data = input_data
        
        # 2. Validate Input
        try:
            validated_input = SchemaValidator.validate_input(ner_data)
            logger.debug("Input schema validation passed")
        except Exception as e:
            logger.error(f"Input validation failed: {str(e)}")
            raise ValueError(f"Invalid input schema: {str(e)}")
        
        # 3. Run Pipeline
        try:
            # FIX: The pipeline returns a DICT containing the RAGOutput object
            pipeline_result = self.pipeline.run(ner_data=ner_data)
            
            # Extract the actual object from the dict
            rag_output = pipeline_result.get("rag_output")
            
            if not rag_output:
                raise ValueError("Pipeline completed but returned no 'rag_output'")
            
            # 4. Return Output
            # We skip the external formatter here because we built the object inside the graph
            # This avoids the 'dict object has no attribute status' error
            return rag_output
            
        except Exception as e:
            logger.error(f"Pipeline execution failed: {str(e)}", exc_info=True)
            
            error_flow = RAGFlow(
                status=AgentStatus.FAILURE,
                response=f"Error: {str(e)}",
                citations=[]
            )
            return RAGOutput(rag_flow=error_flow)
    
    @staticmethod
    def create(
        system_prompt: str,
        index_fields: list[Dict[str, Any]],
        index_name: str,
        ai_index_provider: Optional[Any] = None,
        embedding_provider: Optional[Any] = None,
        llm_provider: Optional[Any] = None,
        ai_search_provider: Optional[Any] = None,
        env_config: Optional[Any] = None,
        **kwargs
    ) -> "RAGAgent":
        from src.agents.rag.config import IndexFieldConfig, RAGAgentSettings
        
        field_configs = [
            IndexFieldConfig(**field) if isinstance(field, dict) else field
            for field in index_fields
        ]
        
        settings = RAGAgentSettings(
            system_prompt=system_prompt,
            index_fields=field_configs,
            index_name=index_name,
            ai_index_provider=ai_index_provider,
            embedding_provider=embedding_provider,
            llm_provider=llm_provider,
            ai_search_provider=ai_search_provider,
            env_config=env_config,
            **kwargs
        )
        
        return RAGAgent(
            settings,
            ai_index_provider=ai_index_provider,
            embedding_provider=embedding_provider,
            llm_provider=llm_provider,
            ai_search_provider=ai_search_provider
        )