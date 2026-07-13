from __future__ import annotations

import structlog
from langchain_openai import OpenAIEmbeddings

from app.embeddings.base import EmbeddingProvider
from app.utils.exceptions import EmbeddingError

logger = structlog.get_logger(__name__)


class OpenAIEmbedder(EmbeddingProvider):
    """OpenAI embedding provider."""

    MODEL_DIMENSIONS = {
        "text-embedding-3-large": 256,
        "text-embedding-3-small": 1536,
        "text-embedding-ada-002": 1536,
    }

    def __init__(
        self,
        model_name: str = "text-embedding-3-large",
        dimension: int | None = None,
        api_key: str | None = None,
    ) -> None:
        dim = dimension or self.MODEL_DIMENSIONS.get(model_name, 256)
        super().__init__(model_name, dim)
        self._client = OpenAIEmbeddings(
            model=model_name,
            dimensions=dim,
            openai_api_key=api_key,
        )
        logger.info("openai_embedder_initialized", model=model_name, dimension=dim)

    def embed_text(self, text: str) -> list[float]:
        try:
            return self._client.embed_query(text)
        except Exception as e:
            raise EmbeddingError(f"OpenAI embedding failed: {e}")

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        try:
            return self._client.embed_documents(texts)
        except Exception as e:
            raise EmbeddingError(f"OpenAI batch embedding failed: {e}")

    async def aembed_text(self, text: str) -> list[float]:
        try:
            return await self._client.aembed_query(text)
        except Exception as e:
            raise EmbeddingError(f"OpenAI async embedding failed: {e}")

    async def aembed_texts(self, texts: list[str]) -> list[list[float]]:
        try:
            return await self._client.aembed_documents(texts)
        except Exception as e:
            raise EmbeddingError(f"OpenAI async batch embedding failed: {e}")
