# src/agents/sql/config.py
"""
SQL Agent Configuration
Following RIAA Prime configuration patterns with SQL_ prefix
"""

from pydantic_settings import BaseSettings
from typing import Optional


class SQLAgentSettings(BaseSettings):
    """
    SQL Agent configuration settings
    Loaded from environment variables with SQL_ prefix
    """

    # Template Matching Configuration
    SQL_SIMILARITY_WEIGHT: float = 0.50
    SQL_INTENT_WEIGHT: float = 0.25
    SQL_ENTITY_WEIGHT: float = 0.25
    SQL_MIN_CONFIDENCE: float = 0.75
    SQL_MISSING_ENTITY_PENALTY: float = 0.05

    # Vector Store Configuration
    SQL_VECTOR_DIMENSIONS: int = 384
    SQL_SEARCH_TOP_K: int = 4
    SQL_MIN_SIMILARITY: float = 0.70
    SQL_TEMPLATES_FILE: str = "./data/templates.json"

    # Azure AI Search (Vector Store)
    SQL_AZURE_SEARCH_ENDPOINT: Optional[str] = None
    SQL_AZURE_SEARCH_KEY: Optional[str] = None
    SQL_AZURE_SEARCH_INDEX_NAME: str = "nlp2sql-templates"

    # SQL Execution Configuration
    SQL_TIMEOUT_SECONDS: int = 30
    SQL_MAX_ROWS_LIMIT: int = 10000
    SQL_RESULT_TRUNCATE_AT: int = 100

    # Starburst Galaxy / Trino Configuration
    TRINO_HOST: str
    TRINO_PORT: int = 443
    TRINO_USER: str
    TRINO_PASSWORD: str
    TRINO_CATALOG: str = "fundae_ai"
    TRINO_SCHEMA: str = "ai_datasets"
    TRINO_HTTP_SCHEME: str = "https"
    TRINO_VERIFY_SSL: bool = True

    # LLM Fallback Configuration
    SQL_ENABLE_LLM_FALLBACK: bool = True
    SQL_LLM_MODEL: str = "gpt-5-mini"
    SQL_LLM_MAX_TOKENS: int = 2000
    SQL_LLM_TEMPERATURE: float = 0.0

    # Azure OpenAI for LLM Fallback (reuse main config or separate)
    SQL_OPENAI_API_ENDPOINT: Optional[str] = None
    SQL_OPENAI_API_KEY: Optional[str] = None
    SQL_OPENAI_DEPLOYMENT: Optional[str] = None
    SQL_OPENAI_API_VERSION: str = "2024-08-01-preview"

    # Feature Flags
    SQL_ENABLE_ENHANCED_RESPONSE: bool = True
    SQL_ENABLE_AUTO_SAVE_TEMPLATES: bool = True
    SQL_ENABLE_SQL_VALIDATION: bool = True
    SQL_ENABLE_QUERY_CACHING: bool = False

    # Embedding Model Configuration
    SQL_EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    SQL_EMBEDDING_CACHE_DIR: str = "./models"

    # Logging
    SQL_LOG_LEVEL: str = "INFO"
    SQL_ENABLE_DEBUG_MODE: bool = False

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True
        extra = "ignore"  # ← Added this line


# Global settings instance
_settings: Optional[SQLAgentSettings] = None


def get_sql_settings() -> SQLAgentSettings:
    """
    Get or create SQL Agent settings singleton

    Returns:
        SQLAgentSettings instance
    """
    global _settings
    if _settings is None:
        _settings = SQLAgentSettings()
    return _settings


def reload_sql_settings() -> SQLAgentSettings:
    """
    Force reload settings from environment

    Useful for testing or hot-reloading configuration

    Returns:
        New SQLAgentSettings instance
    """
    global _settings
    _settings = SQLAgentSettings()
    return _settings
