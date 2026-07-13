from __future__ import annotations

import tempfile
from unittest.mock import patch

import pytest

from app.embeddings import (
    EmbeddingCache,
    HuggingFaceEmbedder,
    get_embedder,
    list_embedders,
)
from app.utils.exceptions import EmbeddingError

MOCK_KEY = "sk-test-fake-key"


@patch.dict("os.environ", {"OPENAI_API_KEY": MOCK_KEY})
def test_list_embedders() -> None:
    embedders = list_embedders()
    assert "openai" in embedders
    assert "huggingface" in embedders
    assert "gemini" in embedders


@patch.dict("os.environ", {"OPENAI_API_KEY": MOCK_KEY})
@patch("app.embeddings.openai_embedder.OpenAIEmbeddings")
def test_get_embedder_valid(mock_embeddings) -> None:
    embedder = get_embedder("openai", model_name="text-embedding-3-large", dimension=256)
    assert embedder is not None
    assert embedder.dimension == 256


def test_get_embedder_invalid() -> None:
    with pytest.raises(EmbeddingError):
        get_embedder("nonexistent")


@patch.dict("os.environ", {"OPENAI_API_KEY": MOCK_KEY})
@patch("app.embeddings.openai_embedder.OpenAIEmbeddings")
def test_embedder_dimensions(mock_embeddings) -> None:
    from app.embeddings import OpenAIEmbedder

    embedder = OpenAIEmbedder(model_name="text-embedding-3-large", dimension=256)
    assert embedder.dimension == 256
    assert embedder.model_name == "text-embedding-3-large"


def _make_cache(tmpdir: str) -> EmbeddingCache:
    return EmbeddingCache(cache_dir=tmpdir, size_limit=2**30)


def test_embedding_cache() -> None:
    tmpdir = tempfile.mkdtemp()
    try:
        cache = _make_cache(tmpdir)
        text = "test text"
        model = "test-model"
        embedding = [0.1, 0.2, 0.3]

        assert cache.get(text, model) is None
        cache.set(text, model, embedding)
        cached = cache.get(text, model)
        assert cached == embedding

        stats = cache.stats
        assert stats["hit_rate"] > 0
        assert stats["cache_size"] > 0

        cache.clear()
        assert cache.get(text, model) is None
    finally:
        cache.close()
        import shutil
        import time
        time.sleep(0.1)
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_embedding_cache_batch() -> None:
    tmpdir = tempfile.mkdtemp()
    try:
        cache = _make_cache(tmpdir)
        texts = ["text1", "text2", "text3"]
        model = "test-model"
        embeddings = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]

        hits, misses = cache.get_batch(texts, model)
        assert len(hits) == 0
        assert len(misses) == 3

        cache.set_batch(texts, model, embeddings, misses)
        hits2, misses2 = cache.get_batch(texts, model)
        assert len(hits2) == 3
        assert len(misses2) == 0

        cache.clear()
    finally:
        cache.close()
        import shutil
        import time
        time.sleep(0.1)
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_huggingface_embedder_initialization() -> None:
    embedder = HuggingFaceEmbedder(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        dimension=384,
        device="cpu",
    )
    assert embedder.dimension == 384
    assert "MiniLM" in embedder.model_name
