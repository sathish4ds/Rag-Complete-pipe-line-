# RAG System

> Enterprise-grade Retrieval-Augmented Generation system with modular pipeline, advanced RAG techniques, evaluation, observability, and deployment.

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![CI](https://github.com/user/rag-system/actions/workflows/ci.yml/badge.svg)](https://github.com/user/rag-system/actions)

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
- Self-RAG (retrieve → check → generate → critique → regenerate)
- Corrective RAG (relevance check → web search fallback)
- Adaptive RAG (route by query complexity)
- Agentic retrieval (tool-calling agent)
- **Knowledge Graph RAG** (entity extraction + graph traversal)
- **Multi-modal RAG** (text + image understanding)
- **SQL RAG** (text-to-SQL querying)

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
- OpenAI API key (or alternative LLM)

### Installation

```bash
# Clone the repository
git clone https://github.com/user/rag-system.git
cd rag-system

# Setup virtual environment
python3.11 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt

# Configure environment
cp .env.example .env
# Edit .env with your API keys

# Setup pre-commit hooks
pre-commit install
```

### Configuration

Edit `.env` with your API keys:

```env
OPENAI_API_KEY=sk-your-key
LANGCHAIN_API_KEY=ls-your-key     # Optional
LANGCHAIN_TRACING_V2=true         # Optional
```

---

## Usage

### Start the API Server

```bash
# Development (hot reload)
make dev

# Production
make run-api
# API available at http://localhost:8000
# Docs at http://localhost:8000/docs
```

### Start the UI

```bash
make run-ui
# UI available at http://localhost:8501
```

### API Endpoints

#### `POST /ingest` — Ingest Documents

```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "file_paths": ["data/sample_docs/example.pdf"],
    "chunk_strategy": "recursive",
    "chunk_size": 512,
    "chunk_overlap": 128,
    "embedding_model": "text-embedding-3-large"
  }'
```

#### `POST /query` — Ask Questions

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the main topic of the document?",
    "top_k": 5,
    "retrieval_strategy": "dense",
    "rerank": true
  }'
```

#### `POST /evaluate` — Evaluate RAG Quality

```bash
curl -X POST http://localhost:8000/evaluate \
  -H "Content-Type: application/json" \
  -d '{
    "questions": ["What is RAG?"],
    "answers": ["RAG combines retrieval and generation..."],
    "contexts": [["Retrieval-Augmented Generation..."]],
    "evaluator_type": "ragas"
  }'
```

#### `POST /evaluate/benchmark` — Benchmark Strategies

```bash
curl -X POST http://localhost:8000/evaluate/benchmark \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["What is machine learning?"],
    "ground_truth": [["machine learning", "artificial intelligence"]],
    "strategies": ["dense", "bm25", "hybrid"]
  }'
```

#### `GET /health` — Health Check

```bash
curl http://localhost:8000/health
```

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
# Build and start all services
docker compose build
docker compose up -d

# Services:
# - API: http://localhost:8000
# - UI:  http://localhost:8501
# - Chroma: http://localhost:8001

# View logs
docker compose logs -f

# Stop
docker compose down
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

## Project Structure

```
rag-system/
├── app/                    # Main application
│   ├── ingestion/          # Document loaders (8 formats)
│   ├── chunking/           # Chunking strategies (6)
│   ├── embeddings/         # Embedding providers + caching
│   ├── vectordb/           # Vector DB backends (4)
│   ├── retrieval/          # Retrieval strategies (6)
│   ├── reranking/          # Cross-encoder reranking
│   ├── llm/                # LLM providers (4) + fallback
│   ├── prompts/            # Prompt templates
│   ├── evaluation/         # RAGAS + DeepEval + metrics
│   ├── observability/      # LangSmith + MLflow + W&B
│   ├── advanced_rag/       # Self-RAG, HyDE, GraphRAG, etc.
│   ├── api/                # FastAPI server
│   ├── ui/                 # Streamlit dashboard
│   ├── config/             # Pydantic settings
│   └── utils/              # Decorators, exceptions, helpers
├── notebooks/              # 10 Jupyter notebooks
├── tests/                  # Unit + integration + API tests
├── docker/                 # Dockerfile + compose
├── scripts/                # Shell scripts
├── examples/               # Example usage scripts
└── docs/                   # Documentation
```

---

## Testing

```bash
# Run all tests with coverage
make test

# Unit tests only
make test-unit

# Integration tests
make test-integration

# API tests
make test-api
```

---

## Coding Standards

- **SOLID principles** — Single responsibility, dependency injection
- **Config-driven** — Pydantic settings from `.env` + YAML
- **Fully typed** — Mypy strict mode
- **Error handling** — Custom exception hierarchy
- **Logging** — Structured JSON logging with structlog
- **Testing** — pytest with 80%+ coverage

---

## License

MIT

---

## Key Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Framework | LangChain | Mature RAG ecosystem, LangSmith integration |
| Vector DB | Chroma | Simple, file-based, zero-config |
| LLM | OpenAI | Best structured output, streaming |
| Embeddings | text-embedding-3-large | Highest quality via API |
| Evaluation | RAGAS + DeepEval | Industry standard metrics |
