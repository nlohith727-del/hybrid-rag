"""HTTP clients for local (Ollama) and cloud (OpenAI-compatible) LLM providers."""

from __future__ import annotations

from typing import Protocol
from urllib.parse import urlparse

import httpx

from rag_engine.core.exceptions import LLMServiceError
from rag_engine.core.logging import get_logger

logger = get_logger(__name__)


class LLMProvider(Protocol):
    """Interface implemented by all LLM backend providers."""

    @property
    def model_name(self) -> str:
        """Configured model identifier."""
        ...

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a completion from system and user prompts."""
        ...


class OllamaLLMProvider:
    """Local LLM provider using Ollama's `/api/chat` HTTP endpoint."""

    def __init__(
        self,
        model: str = "llama3.2:3b",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.0,
        timeout_seconds: int = 60,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._temperature = temperature
        self._timeout_seconds = timeout_seconds
        self._transport = transport

    @property
    def model_name(self) -> str:
        return self._model

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Send a chat completion request to local Ollama."""
        url = f"{self._base_url}/api/chat"
        payload = {
            "model": self._model,
            "stream": False,
            "options": {"temperature": self._temperature},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }

        try:
            with httpx.Client(
                timeout=self._timeout_seconds,
                transport=self._transport,
            ) as client:
                response = client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
        except httpx.ConnectError as exc:
            logger.error("Could not connect to Ollama at %s: %s", url, exc)
            raise LLMServiceError(
                f"Cannot reach local Ollama server at {self._base_url}. "
                "Start Ollama and pull the model before querying."
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMServiceError(
                f"Ollama request timed out after {self._timeout_seconds}s."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise LLMServiceError(
                f"Ollama returned HTTP {exc.response.status_code}: {exc.response.text}"
            ) from exc
        except ValueError as exc:
            raise LLMServiceError("Ollama returned invalid JSON.") from exc

        content = data.get("message", {}).get("content")
        if not isinstance(content, str) or not content.strip():
            raise LLMServiceError("Ollama returned an empty response.")
        return content.strip()


class OpenAICompatibleLLMProvider:
    """Cloud or self-hosted OpenAI-compatible `/v1/chat/completions` provider."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        temperature: float = 0.0,
        timeout_seconds: int = 60,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key.strip():
            raise LLMServiceError(
                "OPENAI_API_KEY is required when LLM_PROVIDER='openai'."
            )
        self._api_key = api_key
        self._model = model
        normalized_url = base_url.rstrip("/")
        if not urlparse(normalized_url).path.strip("/"):
            normalized_url = f"{normalized_url}/v1"
        self._base_url = normalized_url
        self._temperature = temperature
        self._timeout_seconds = timeout_seconds
        self._transport = transport

    @property
    def model_name(self) -> str:
        return self._model

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Send a chat completion request to an OpenAI-compatible endpoint."""
        url = f"{self._base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self._model,
            "temperature": self._temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }

        try:
            with httpx.Client(
                timeout=self._timeout_seconds,
                transport=self._transport,
            ) as client:
                response = client.post(url, headers=headers, json=payload)
                response.raise_for_status()
                data = response.json()
        except httpx.ConnectError as exc:
            raise LLMServiceError(
                f"Cannot reach LLM endpoint at {self._base_url}: {exc}"
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMServiceError(
                f"LLM request timed out after {self._timeout_seconds}s."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise LLMServiceError(
                f"LLM endpoint returned HTTP {exc.response.status_code}: "
                f"{exc.response.text}"
            ) from exc
        except ValueError as exc:
            raise LLMServiceError("LLM endpoint returned invalid JSON.") from exc

        choices = data.get("choices") or []
        if not choices:
            raise LLMServiceError("LLM endpoint returned zero choices.")
        content = choices[0].get("message", {}).get("content")
        if not isinstance(content, str) or not content.strip():
            raise LLMServiceError("LLM endpoint returned an empty completion.")
        return content.strip()
