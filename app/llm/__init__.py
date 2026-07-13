from __future__ import annotations

from typing import Any

from app.llm.base import LLMProvider
from app.llm.claude_client import ClaudeClient
from app.llm.fallback_manager import FallbackManager
from app.llm.gemini_client import GeminiClient
from app.llm.ollama_client import OllamaClient
from app.llm.openai_client import OpenAIClient
from app.llm.streaming_handler import StreamingHandler
from app.llm.structured_output import StructuredOutput
from app.utils.exceptions import LLMError

_LLM_REGISTRY: dict[str, type[LLMProvider]] = {
    "openai": OpenAIClient,
    "gemini": GeminiClient,
    "claude": ClaudeClient,
    "ollama": OllamaClient,
}


def get_llm(name: str, **kwargs: Any) -> LLMProvider:
    """Factory function to get an LLM provider by name."""
    llm_cls = _LLM_REGISTRY.get(name)
    if llm_cls is None:
        raise LLMError(
            f"Unknown LLM provider: {name}. Available: {list(_LLM_REGISTRY.keys())}"
        )
    return llm_cls(**kwargs)


def list_llms() -> list[str]:
    return list(_LLM_REGISTRY.keys())


__all__ = [
    "LLMProvider",
    "OpenAIClient",
    "GeminiClient",
    "ClaudeClient",
    "OllamaClient",
    "FallbackManager",
    "StreamingHandler",
    "StructuredOutput",
    "get_llm",
    "list_llms",
]
