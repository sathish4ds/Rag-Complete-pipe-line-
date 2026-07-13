from __future__ import annotations

from unittest.mock import Mock, patch

import pytest
from langchain_core.documents import Document

from app.reranking import CrossEncoderReranker, RerankingPipeline, get_reranker, list_rerankers
from app.utils.exceptions import RerankingError


def test_list_rerankers() -> None:
    rerankers = list_rerankers()
    assert "cross_encoder" in rerankers


def test_get_reranker_invalid() -> None:
    with pytest.raises(RerankingError):
        get_reranker("nonexistent")


def test_cross_encoder_reranker_empty() -> None:
    reranker = CrossEncoderReranker(
        model_name="cross-encoder/ms-marco-MiniLM-L-4-v2", top_k=3
    )
    with pytest.raises(RerankingError):
        reranker.rerank("test query", [])


def test_cross_encoder_reranker_initialization() -> None:
    reranker = CrossEncoderReranker(
        model_name="cross-encoder/ms-marco-MiniLM-L-4-v2",
        top_k=5,
        device="cpu",
    )
    assert reranker.top_k == 5
    assert "MiniLM" in reranker.model_name


@patch("app.reranking.cross_encoder_reranker.CrossEncoder")
def test_reranker_scores(mock_cross_encoder) -> None:
    mock_model = Mock()
    mock_model.predict.return_value = [0.1, 0.9, 0.5]
    mock_cross_encoder.return_value = mock_model

    reranker = CrossEncoderReranker(
        model_name="cross-encoder/ms-marco-MiniLM-L-4-v2",
        top_k=3,
        device="cpu",
    )

    docs = [
        Document(page_content="not relevant", metadata={"id": "1"}),
        Document(page_content="very relevant content here", metadata={"id": "2"}),
        Document(page_content="somewhat relevant", metadata={"id": "3"}),
    ]

    result = reranker.rerank_with_scores("test query", docs)
    assert len(result) == 3
    assert result[0][0].metadata["id"] == "2"


def test_reranking_pipeline() -> None:
    mock_retriever = Mock()
    mock_retriever.retrieve.return_value = [
        Document(page_content="doc 1"),
        Document(page_content="doc 2"),
        Document(page_content="doc 3"),
    ]

    mock_reranker = Mock()
    mock_reranker.rerank_with_scores.return_value = [
        (Document(page_content="doc 2"), 0.9),
        (Document(page_content="doc 1"), 0.5),
    ]

    pipeline = RerankingPipeline(
        retriever=mock_retriever,
        reranker=mock_reranker,
        retrieval_k=5,
        final_k=2,
    )

    result = pipeline.run("test query")
    assert result.num_results == 2
    assert result.strategy is not None
