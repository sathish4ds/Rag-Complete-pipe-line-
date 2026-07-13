from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from app.utils.exceptions import LLMError


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    def __init__(self, model_name: str, temperature: float = 0.0) -> None:
        self.model_name = model_name
        self.temperature = temperature

    @abstractmethod
    def generate(self, prompt: str, **kwargs: Any) -> str:
        """Generate text from a prompt."""
        ...

    @abstractmethod
    async def agenerate(self, prompt: str, **kwargs: Any) -> str:
        """Async generate text from a prompt."""
        ...

    @abstractmethod
    def stream(self, prompt: str, **kwargs: Any) -> Any:
        """Stream generated text."""
        ...

    @abstractmethod
    def generate_structured(self, prompt: str, output_schema: type, **kwargs: Any) -> Any:
        """Generate structured output matching a schema."""
        ...

    def to_langchain(self):
        """Convert to LangChain chat model interface."""
        raise NotImplementedError
