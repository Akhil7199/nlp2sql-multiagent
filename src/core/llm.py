import openai
import logging
from typing import Optional, AsyncGenerator
from src.core.config import settings

logger = logging.getLogger(__name__)

class LLMClient:
    """
    Centralized client for LLM interactions.
    Supports switching between OpenAI, Anthropic, and Azure OpenAI with Streaming support.
    """

    def __init__(self, provider: str = "azure"):
        self.provider = provider.lower()

        if self.provider == "openai":
            # Use standard client for non-streaming, but typically 
            # for production-ready streaming, an async client is preferred.
            self.client = openai.OpenAI(api_key=settings.OPENAI_API_KEY)
            self.model = "gpt-4-turbo"

        elif self.provider == "anthropic":
            self.model = "claude-3-opus-20240229"
            pass

        elif self.provider == "azure":
            # Validation: Check if keys are loaded
            if not settings.OPENAI_API_KEY or not settings.OPENAI_API_ENDPOINT:
                logger.error("Azure OpenAI Key or Endpoint is missing in .env")

            # REFACTORED: Use AsyncAzureOpenAI to support non-blocking streaming
            self.client = openai.AsyncAzureOpenAI(
                api_key=settings.OPENAI_API_KEY,
                api_version=settings.API_VERSION,
                azure_endpoint=settings.OPENAI_API_ENDPOINT,
            )
            self.model = settings.DEPLOYMENT_ID

        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}")

    async def get_response(
        self, system_prompt: str, user_query: str, temperature: float = 0.0
    ) -> str:
        """Standard method to get a full text response from the LLM."""
        try:
            if self.provider in ["openai", "azure"]:
                response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_query},
                    ],
                    temperature=temperature if self.provider == "openai" else None
                )
                return response.choices[0].message.content

            elif self.provider == "anthropic":
                return "Anthropic support pending package installation."

        except Exception as e:
            logger.error(f"LLM Call Failed for provider {self.provider}: {e}")
            raise e

    async def get_streaming_response(
        self, 
        system_prompt: str, 
        user_query: str, 
        temperature: float = 1.0, 
        model: Optional[str] = None # Changed default to None
    ) -> AsyncGenerator[str, None]:
        """
        Asynchronously streams the LLM response chunk by chunk.
        """
        try:
            if self.provider == "azure":
                # 1. LOGIC FIX: Prioritize the passed model, fallback to self.model
                # In Azure, the 'model' parameter must match your Deployment Name
                target_model = model if model and model != "None" else self.model
                
                logger.info(f"📡 Streaming LLM Call via {self.provider} (Deployment: {target_model})")

                stream = await self.client.chat.completions.create(
                    model=target_model, # Using the resolved model name
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_query},
                    ],
                    temperature=temperature,
                    stream=True
                )
                async for chunk in stream:
                    if chunk.choices and len(chunk.choices) > 0:
                        content = chunk.choices[0].delta.content
                        if content:
                            yield content
            else:
                yield "Streaming only implemented for Azure provider currently."
                
        except Exception as e:
            logger.error(f"Streaming LLM Call Failed: {e}")
            yield f"Error generating stream: {str(e)}"

            
# Default to Azure
llm_client = LLMClient(provider="azure")