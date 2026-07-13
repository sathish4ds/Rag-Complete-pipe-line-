from __future__ import annotations

from fastapi.testclient import TestClient

from app.api.server import app

client = TestClient(app)


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "version" in data


def test_health_response_model() -> None:
    response = client.get("/health")
    data = response.json()
    assert "uptime_seconds" in data
    assert "num_documents" in data
    assert "vector_db" in data


def test_query_endpoint_no_documents() -> None:
    response = client.post(
        "/query",
        json={
            "query": "test question",
            "top_k": 5,
            "retrieval_strategy": "dense",
            "rerank": False,
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data


def test_query_empty_query() -> None:
    response = client.post(
        "/query",
        json={
            "query": "",
            "top_k": 5,
        },
    )
    assert response.status_code == 200


def test_ingest_empty_file_paths() -> None:
    response = client.post(
        "/ingest",
        json={
            "file_paths": [],
            "chunk_strategy": "recursive",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "error"


def test_evaluate_endpoint() -> None:
    response = client.post(
        "/evaluate",
        json={
            "questions": ["What is AI?"],
            "answers": ["AI is artificial intelligence."],
            "contexts": [["Artificial intelligence (AI) is intelligence demonstrated by machines."]],
            "evaluator_type": "ragas",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert "results" in data or "error" in data


def test_invalid_endpoint() -> None:
    response = client.get("/nonexistent")
    assert response.status_code == 404
