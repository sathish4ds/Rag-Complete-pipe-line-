# RAG Complete Pipeline

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![CI](https://github.com/sathish4ds/Rag-Complete-pipe-line-/actions/workflows/ci.yml/badge.svg)](https://github.com/sathish4ds/Rag-Complete-pipe-line-/actions)

> A production-ready, modular RAG framework — not another chatbot demo.

---

## Why I Built This

During enterprise GenAI projects, I found myself repeatedly rebuilding the same RAG components for different use cases.

This project is my attempt to create a **reusable enterprise RAG framework** that demonstrates production-ready design patterns rather than a simple chatbot.

It includes **modular ingestion**, **multiple chunking strategies**, **hybrid retrieval**, **reranking**, **evaluation**, **observability**, and **deployment**.

The goal is to help AI engineers build **scalable RAG systems** instead of one-off demos.

---

## Project Overview

**RAG Complete Pipeline** is an end-to-end Retrieval-Augmented Generation system built in Python 3.11. It provides a modular architecture covering everything from document ingestion to production deployment, with built-in evaluation and observability.

- **8 document formats** — PDF, DOCX, TXT, CSV, XLSX, JSON, HTML, Markdown
- **6 chunking strategies** — Fixed, Recursive, Semantic, Page-wise, Section-aware, Sliding Window
- **4 vector backends** — Chroma, FAISS, Qdrant, Weaviate
- **6 retrieval methods** — Dense, BM25, Hybrid, Multi-Query, Parent-Child, Context Compression
- **9 advanced RAG techniques** — Self-RAG, HyDE, Corrective RAG, Adaptive RAG, Graph RAG, and more
- **4 LLM providers** — OpenAI, Gemini, Claude, Ollama

---

## Demo

<!-- Drop your screenshots into assets/screenshots/ and they'll appear here automatically -->

| Streamlit UI | Chat Interface |
|:---:|:---:|
| ![Streamlit UI](assets/screenshots/streamlit-ui.png) | ![Chat Window](assets/screenshots/chat-window.png) |

| Retrieved Chunks | Evaluation Dashboard |
|:---:|:---:|
| ![Retrieved Chunks](assets/screenshots/retrieved-chunks.png) | ![Evaluation Dashboard](assets/screenshots/evaluation-dashboard.png) |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        User Interface                        │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐   │
│  │ Streamlit │  │  FastAPI  │  │ Notebooks │  │   CLI    │   │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘   │
├───────┴──────────────┴──────────────┴──────────────┴───────┤
│                    Orchestration Layer                       │
│  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────────────┐  │
│  │Retrieval│ │Reranking│ │  LLM    │ │ Advanced RAG    │  │
│  │Pipeline │ │Pipeline │ │ Layer   │ │ (Self-RAG,HyDE, │  │
│  └────┬────┘ └────┬────┘ └────┬────┘ │ GraphRAG, etc.)  │  │
├───────┴──────────────┴──────────────┴─────────────────────┤
│                   Processing Pipeline                       │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────────┐ │
│  │Ingestion │ │ Chunking │ │Embeddings│ │  Vector DB   │ │
│  │(8 formats)│ │(6 strats)│ │(5 models)│ │(4 backends)  │ │
│  └──────────┘ └──────────┘ └──────────┘ └──────────────┘ │
├─────────────────────────────────────────────────────────────┤
│              Observability & Evaluation                      │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────────┐ │
│  │ LangSmith│ │  MLflow  │ │  RAGAS   │ │   DeepEval   │ │
│  └──────────┘ └──────────┘ └──────────┘ └──────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

---

## Features

### Core Pipeline

| Component | Options |
|-----------|---------|
| **Ingestion** | PDF, DOCX, TXT, CSV, XLSX, JSON, HTML, Markdown |
| **Chunking** | Fixed, Recursive, Semantic, Page-wise, Section-aware, Sliding Window |
| **Embeddings** | OpenAI, Gemini, BGE, MiniLM, E5 (with caching) |
| **Vector DB** | Chroma, FAISS, Qdrant, Weaviate |
| **Retrieval** | Dense, BM25, Hybrid, Multi-Query, Parent-Child, Context Compression |
| **Reranking** | Cross-encoder (BGE, MiniLM) |
| **LLM** | OpenAI, Gemini, Claude, Ollama |

### Advanced RAG

- Query rewriting & expansion
- Hypothetical Document Embeddings (HyDE)
- Self-RAG (retrieve -> check -> generate -> critique -> regenerate)
- Corrective RAG (relevance check -> web search fallback)
- Adaptive RAG (route by query complexity)
- Agentic retrieval (tool-calling agent)
- Knowledge Graph RAG (entity extraction + graph traversal)
- Multi-modal RAG (text + image understanding)
- SQL RAG (text-to-SQL querying)

### Evaluation & Observability

| Feature | Tools |
|---------|-------|
| **Metrics** | Faithfulness, Context Precision/Recall, Answer Relevancy, Groundedness, Hallucination Score |
| **Frameworks** | RAGAS, DeepEval |
| **Monitoring** | LangSmith, MLflow, Weights & Biases |
| **Profiling** | Latency (P50/P95/P99), Token Usage, Error Tracking |

---

## Quick Start

### Prerequisites

- Python 3.11+
- OpenAI API key (or alternative LLM provider)

### Installation

```bash
git clone https://github.com/sathish4ds/Rag-Complete-pipe-line-.git
cd Rag-Complete-pipe-line-
python3.11 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r requirements-dev.txt
cp .env.example .env
pre-commit install
```

### Configuration

Edit `.env` with your API keys:

```env
OPENAI_API_KEY=sk-your-key
LANGCHAIN_API_KEY=ls-your-key     # Optional
LANGCHAIN_TRACING_V2=true         # Optional
```

### Start the System

```bash
# API server (development mode with hot reload)
make dev

# Streamlit UI
make run-ui
```

- API: http://localhost:8000
- API Docs: http://localhost:8000/docs
- UI: http://localhost:8501

---

## Usage

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/ingest` | POST | Ingest documents into the vector store |
| `/query` | POST | Ask questions against ingested documents |
| `/evaluate` | POST | Evaluate RAG quality with RAGAS/DeepEval |
| `/evaluate/benchmark` | POST | Benchmark different retrieval strategies |
| `/health` | GET | Health check |

### Python SDK

```python
from app.ingestion import load_document
from app.chunking import RecursiveChunker
from app.embeddings import OpenAIEmbedder
from app.vectordb import ChromaClient
from app.retrieval import DenseRetriever
from app.llm import OpenAIClient

# 1. Load document
docs = load_document("data/sample_docs/example.pdf")

# 2. Chunk
chunker = RecursiveChunker(chunk_size=512, chunk_overlap=128)
chunks = chunker.chunk(docs)

# 3. Embed & index
embedder = OpenAIEmbedder()
vectordb = ChromaClient(embedding_function=embedder.to_langchain())
vectordb.add_documents(chunks)

# 4. Retrieve
retriever = DenseRetriever(vector_store=vectordb, top_k=5)
results = retriever.retrieve("What is the main topic?")

# 5. Generate
llm = OpenAIClient()
answer = llm.generate(f"Answer based on: {results[0].page_content}")
```

---

## Docker Deployment

```bash
docker compose build
docker compose up -d

# Services
# - API:      http://localhost:8000
# - UI:       http://localhost:8501
# - Chroma:   http://localhost:8001
```

---

## Notebooks

| Notebook | Description |
|----------|-------------|
| [01](notebooks/01_document_ingestion.py) | Document parsing experiments |
| [02](notebooks/02_chunking_experiments.py) | Chunking strategy comparison |
| [03](notebooks/03_embedding_comparison.py) | Embedding model benchmark |
| [04](notebooks/04_retrieval_benchmark.py) | Retrieval strategy comparison |
| [05](notebooks/05_reranker_testing.py) | Cross-encoder reranking |
| [06](notebooks/06_end_to_end_pipeline.py) | End-to-end RAG pipeline |
| [07](notebooks/07_hybrid_search_testing.py) | Hybrid search alpha tuning |
| [08](notebooks/08_latency_benchmark.py) | Latency profiling |
| [09](notebooks/09_hallucination_analysis.py) | Hallucination detection |
| [10](notebooks/10_rag_evaluation.py) | RAGAS evaluation |

Run with: `jupyter lab notebooks/` or `pip install jupytext && jupytext --to notebook notebooks/*.py`

---

## Testing

```bash
make test              # All tests with coverage
make test-unit         # Unit tests only
make test-integration  # Integration tests
make test-api          # API tests
```

---

## License

MIT
