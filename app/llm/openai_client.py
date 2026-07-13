from __future__ import annotations

from typing import Any

import structlog
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from app.llm.base import LLMProvider
from app.utils.exceptions import LLMProviderError

logger = structlog.get_logger(__name__)


class OpenAIClient(LLMProvider):
    """OpenAI LLM provider."""

    def __init__(
        self,
        model_name: str = "gpt-4o-mini",
        temperature: float = 0.0,
        api_key: str | None = None,
        max_retries: int = 3,
    ) -> None:
        super().__init__(model_name, temperature)
        self._client = ChatOpenAI(
            model=model_name,
            temperature=temperature,
            openai_api_key=api_key,
            max_retries=max_retries,
        )
        logger.info("openai_initialized", model=model_name)

    def generate(self, prompt: str, **kwargs: Any) -> str:
        try:
            response = self._client.invoke(prompt, **kwargs)
            return response.content if hasattr(response, "content") else str(response)
        except Exception as e:
            raise LLMProviderError(f"OpenAI generation failed: {e}")

    async def agenerate(self, prompt: str, **kwargs: Any) -> str:
        try:
            response = await self._client.ainvoke(prompt, **kwargs)
            return response.content if hasattr(response, "content") else str(response)
        except Exception as e:
            raise LLMProviderError(f"OpenAI async generation failed: {e}")

    def stream(self, prompt: str, **kwargs: Any) -> Any:
        try:
            return self._client.stream(prompt, **kwargs)
        except Exception as e:
            raise LLMProviderError(f"OpenAI streaming failed: {e}")

    def generate_structured(self, prompt: str, output_schema: type, **kwargs: Any) -> Any:
        try:
            structured_llm = self._client.with_structured_output(output_schema)
            return structured_llm.invoke(prompt)
        except Exception as e:
            raise LLMProviderError(f"OpenAI structured generation failed: {e}")

    def to_langchain(self):
        return self._client
