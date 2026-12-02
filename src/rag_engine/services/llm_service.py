"""LLM service wrapper and provider factory configured from Settings."""

from __future__ import annotations

from rag_engine.core.config import Settings
from rag_engine.core.exceptions import LLMServiceError
from rag_engine.infrastructure.llm_client import (
    LLMProvider,
    OllamaLLMProvider,
    OpenAICompatibleLLMProvider,
)


class LLMService:
    """High-level LLM text generation service decoupled from provider transport."""

    def __init__(self, provider: LLMProvider, provider_name: str = "custom") -> None:
        self._provider = provider
        self._provider_name = provider_name

    @property
    def provider_name(self) -> str:
        """Active LLM provider label (e.g. ollama, openai)."""
        return self._provider_name

    @property
    def model_name(self) -> str:
        """Active LLM model name."""
        return self._provider.model_name

    def generate_grounded_answer(self, system_prompt: str, user_prompt: str) -> str:
        """Generate an answer using the configured LLM provider."""
        if not system_prompt.strip() or not user_prompt.strip():
            raise ValueError("Both system_prompt and user_prompt must be non-empty.")
        return self._provider.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )


def create_llm_service(settings: Settings) -> LLMService:
    """Build an LLMService instance from environment-backed Settings."""
    if settings.llm_provider == "ollama":
        provider: LLMProvider = OllamaLLMProvider(
            model=settings.llm_model,
            base_url=settings.llm_base_url,
            temperature=settings.llm_temperature,
            timeout_seconds=settings.llm_timeout_seconds,
        )
        return LLMService(provider=provider, provider_name="ollama")

    if settings.llm_provider == "openai":
        api_key = (
            settings.openai_api_key.get_secret_value()
            if settings.openai_api_key is not None
            else ""
        )
        base_url = (
            "https://api.openai.com/v1"
            if settings.llm_base_url == "http://localhost:11434"
            else settings.llm_base_url
        )
        provider = OpenAICompatibleLLMProvider(
            api_key=api_key,
            model=settings.llm_model,
            base_url=base_url,
            temperature=settings.llm_temperature,
            timeout_seconds=settings.llm_timeout_seconds,
        )
        return LLMService(provider=provider, provider_name="openai")

    raise LLMServiceError(f"Unsupported LLM provider: {settings.llm_provider}")
