from __future__ import annotations

from typing import Any, TypeVar

from pydantic import BaseModel

from app.llm.base import LLMProvider
from app.utils.exceptions import LLMError

T = TypeVar("T", bound=BaseModel)


class StructuredOutput:
    """Generate structured outputs from LLM."""

    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider

    def generate(self, prompt: str, output_model: type[T], **kwargs: Any) -> T:
        """Generate a pydantic model from a prompt."""
        try:
            return self.provider.generate_structured(prompt, output_model, **kwargs)
        except Exception as e:
            raise LLMError(f"Structured output failed: {e}")

    async def agenerate(self, prompt: str, output_model: type[T], **kwargs: Any) -> T:
        """Async generate a pydantic model from a prompt."""
        try:
            return await self.provider.generate_structured(prompt, output_model, **kwargs)
        except Exception as e:
            raise LLMError(f"Async structured output failed: {e}")
