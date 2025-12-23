import os
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    # --- API Configuration ---
    PROJECT_NAME: str = "RIAA Prime"
    API_V1_STR: str = "/api/v1"
    API_KEY: str = "dev-secret-key" 

    # --- LLM Configuration ---
    # These match the variables in your .env file
    OPENAI_API_KEY: Optional[str] = None
    OPENAI_API_ENDPOINT: str | None = None 
    
    # NEW: Allow configuring version from .env (Critical for GPT-4o)
    API_VERSION: str = "2024-02-15-preview" 
    DEPLOYMENT_ID: str = "gpt-4o" 

    # --- SQL Database (Trino) ---
    TRINO_HOST: str = "localhost"
    TRINO_PORT: int = 8080
    TRINO_USER: str = "admin"
    TRINO_CATALOG: str = "mysql"
    TRINO_SCHEMA: str = "default"

    # --- Vector Database (Azure AI Search) ---
    AZURE_SEARCH_ENDPOINT: str | None = None
    AZURE_SEARCH_KEY: str | None = None
    AZURE_SEARCH_INDEX_NAME: str = "contracts-index"

    # Configuration to load from .env file
    model_config = SettingsConfigDict(
        env_file=".env", 
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore"
    )

# Singleton instance
settings = Settings()