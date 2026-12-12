"""Swappable free LLM factory using LangChain's unified init_chat_model API."""

import logging
import os

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel

from app.config.settings import Settings

logger = logging.getLogger(__name__)


class LLMConfigurationError(RuntimeError):
    """Raised when the selected LLM provider cannot be initialized."""


def create_chat_model(settings: Settings) -> BaseChatModel:
    """Initialize the configured chat model without provider-specific business logic."""
    provider = settings.llm_provider
    model = settings.llm_model
    temperature = settings.llm_temperature

    if provider == "groq":
        if not settings.groq_api_key.strip():
            raise LLMConfigurationError(
                "GROQ_API_KEY is empty. Add your free Groq key to backend/.env "
                "or switch LLM_PROVIDER=ollama."
            )
        os.environ["GROQ_API_KEY"] = settings.groq_api_key.strip()
        logger.info("Initializing Groq chat model: %s", model)
        return init_chat_model(model=model, model_provider="groq", temperature=temperature)

    if provider == "google_genai":
        if not settings.google_api_key.strip():
            raise LLMConfigurationError(
                "GOOGLE_API_KEY is empty. Add your free Google AI Studio key to backend/.env "
                "or switch LLM_PROVIDER=ollama."
            )
        os.environ["GOOGLE_API_KEY"] = settings.google_api_key.strip()
        logger.info("Initializing Google Gemini chat model: %s", model)
        return init_chat_model(
            model=model,
            model_provider="google_genai",
            temperature=temperature,
        )

    if provider == "ollama":
        logger.info("Initializing local Ollama chat model: %s at %s", model, settings.ollama_base_url)
        return init_chat_model(
            model=model,
            model_provider="ollama",
            temperature=temperature,
            base_url=settings.ollama_base_url,
        )

    raise LLMConfigurationError(f"Unsupported LLM provider: {provider}")
