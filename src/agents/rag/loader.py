import logging
import os
from src.agents.rag.agent import RAGAgent
from src.agents.rag.config import RAGAgentConfig
from src.agents.rag.prompts import RAG_SYSTEM_PROMPT 

logger = logging.getLogger(__name__)

# Schema configuration matching the Vector Store
INDEX_FIELDS = [
    {"field_name": "chunk_id", "field_type": "String", "is_key": True},
    {"field_name": "chunk", "field_type": "String", "searchable": True},
    {"field_name": "text_vector", "field_type": "SingleCollection", "searchable": True, "dimension": 1536},
    {"field_name": "metadata", "field_type": "String", "searchable": False}
]

def get_rag_agent():
    """
    Factory to create the RAG agent using config and code-based prompts.
    """
    try:
        # Load environment config (Keys, URLs)
        config = RAGAgentConfig() 

        azure_deployment = os.getenv("RAG_EMBEDDING_MODEL", "text-embedding-ada-002")
        config.embedding_model = azure_deployment

        logger.info(f"🚀 INITIALIZING RAG WITH DEPLOYMENT: {config.embedding_model}")

        # deployment_id = os.getenv("RAG_EMBEDDING_MODEL") or config.embedding_model
        # logger.info(f"Initializing RAG with Embedding Deployment: {deployment_id}")
        
        agent = RAGAgent.create(
            system_prompt=RAG_SYSTEM_PROMPT,  # <--- Uses the file-based prompt now
            index_fields=INDEX_FIELDS,
            index_name=config.ai_index_name,
            env_config=config
        )
        logger.info("RAG Agent successfully initialized.")
        return agent
    except Exception as e:
        logger.error(f"Failed to initialize RAG Agent: {e}")
        raise e

# Initialize the backend instance
rag_backend = get_rag_agent()