from __future__ import annotations

import structlog
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from app.embeddings.base import EmbeddingProvider
from app.utils.exceptions import EmbeddingError

logger = structlog.get_logger(__name__)


class GeminiEmbedder(EmbeddingProvider):
    """Google Gemini embedding provider."""

    MODEL_DIMENSIONS = {
        "models/embedding-001": 768,
        "models/text-embedding-004": 768,
    }

    def __init__(
        self,
        model_name: str = "models/embedding-001",
        dimension: int | None = None,
        api_key: str | None = None,
    ) -> None:
        dim = dimension or self.MODEL_DIMENSIONS.get(model_name, 768)
        super().__init__(model_name, dim)
        self._client = GoogleGenerativeAIEmbeddings(
            model=model_name,
            google_api_key=api_key,
        )
        logger.info("gemini_embedder_initialized", model=model_name, dimension=dim)

    def embed_text(self, text: str) -> list[float]:
        try:
            return self._client.embed_query(text)
        except Exception as e:
            raise EmbeddingError(f"Gemini embedding failed: {e}")

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        try:
            return self._client.embed_documents(texts)
        except Exception as e:
            raise EmbeddingError(f"Gemini batch embedding failed: {e}")

    async def aembed_text(self, text: str) -> list[float]:
        try:
            return await self._client.aembed_query(text)
        except Exception as e:
            raise EmbeddingError(f"Gemini async embedding failed: {e}")

    async def aembed_texts(self, texts: list[str]) -> list[list[float]]:
        try:
            return await self._client.aembed_documents(texts)
        except Exception as e:
            raise EmbeddingError(f"Gemini async batch embedding failed: {e}")
