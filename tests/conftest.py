from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langchain_core.documents import Document


@pytest.fixture
def sample_text() -> str:
    return """The Transformer architecture revolutionized natural language processing.
It uses self-attention mechanisms to process sequential data in parallel.
BERT (Bidirectional Encoder Representations from Transformers) was introduced in 2018.
GPT (Generative Pre-trained Transformer) models excel at text generation.
Large Language Models (LLMs) are trained on massive text corpora.
Transfer learning allows fine-tuning pre-trained models for specific tasks.
Attention is all you need - the paper that introduced the Transformer."""


@pytest.fixture
def sample_documents(sample_text: str) -> list[Document]:
    return [
        Document(
            page_content=sample_text,
            metadata={"source": "test.txt", "page": 1, "doc_id": "doc_1"},
        ),
        Document(
            page_content="Machine learning is a subset of artificial intelligence."
            "Deep learning uses neural networks with multiple layers."
            "Supervised learning requires labeled training data.",
            metadata={"source": "test.txt", "page": 2, "doc_id": "doc_1"},
        ),
    ]


@pytest.fixture
def sample_queries() -> list[str]:
    return [
        "What is a Transformer?",
        "How does BERT work?",
        "What is transfer learning?",
    ]


@pytest.fixture
def temp_dir() -> Any:
    import tempfile
    import shutil

    path = Path(tempfile.mkdtemp())
    yield path
    shutil.rmtree(str(path))


@pytest.fixture
def test_document_paths(temp_dir) -> list[Path]:
    paths = []
    files = {
        "test.txt": "This is a test document.\nIt contains multiple lines.\nFor testing purposes.",
        "test.md": "# Test Document\n\nThis is a markdown test.\n\n## Section 1\n\nContent here.",
        "test.json": '{"text": "JSON test document", "metadata": {"key": "value"}}',
    }
    for name, content in files.items():
        path = temp_dir / name
        path.write_text(content)
        paths.append(path)
    return paths
