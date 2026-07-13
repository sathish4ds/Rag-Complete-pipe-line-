from __future__ import annotations

from typing import Any

import structlog
from langchain_ollama import ChatOllama

from app.llm.base import LLMProvider
from app.utils.exceptions import LLMProviderError

logger = structlog.get_logger(__name__)


class OllamaClient(LLMProvider):
    """Ollama local LLM provider."""

    def __init__(
        self,
        model_name: str = "llama3.1",
        temperature: float = 0.0,
        base_url: str = "http://localhost:11434",
        num_predict: int = 2048,
    ) -> None:
        super().__init__(model_name, temperature)
        self._client = ChatOllama(
            model=model_name,
            temperature=temperature,
            base_url=base_url,
            num_predict=num_predict,
        )
        logger.info("ollama_initialized", model=model_name, base_url=base_url)

    def generate(self, prompt: str, **kwargs: Any) -> str:
        try:
            response = self._client.invoke(prompt, **kwargs)
            return response.content if hasattr(response, "content") else str(response)
        except Exception as e:
            raise LLMProviderError(f"Ollama generation failed: {e}")

    async def agenerate(self, prompt: str, **kwargs: Any) -> str:
        try:
            response = await self._client.ainvoke(prompt, **kwargs)
            return response.content if hasattr(response, "content") else str(response)
        except Exception as e:
            raise LLMProviderError(f"Ollama async generation failed: {e}")

    def stream(self, prompt: str, **kwargs: Any) -> Any:
        try:
            return self._client.stream(prompt, **kwargs)
        except Exception as e:
            raise LLMProviderError(f"Ollama streaming failed: {e}")

    def generate_structured(self, prompt: str, output_schema: type, **kwargs: Any) -> Any:
        try:
            structured_llm = self._client.with_structured_output(output_schema)
            return structured_llm.invoke(prompt)
        except Exception as e:
            raise LLMProviderError(f"Ollama structured generation failed: {e}")

    def to_langchain(self):
        return self._client
