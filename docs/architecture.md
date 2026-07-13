# Architecture

## Overview

The RAG System follows a modular, layered architecture with clear separation of concerns. Each layer is independently configurable, testable, and replaceable.

## Layers

### 1. Presentation Layer
- **FastAPI Server** — REST API for production use
- **Streamlit UI** — Interactive dashboard for experimentation
- **CLI / Notebooks** — Direct Python SDK access

### 2. Orchestration Layer
- **Retrieval Pipeline** — Strategy selection, execution, result aggregation
- **Reranking Pipeline** — Retrieve top-K → rerank → top-N
- **LLM Layer** — Provider abstraction, fallback management, streaming
- **Advanced RAG** — Complex pipeline orchestration (Self-RAG, Corrective RAG, etc.)

### 3. Processing Pipeline
- **Ingestion** — Format detection, parsing, metadata extraction
- **Chunking** — Strategy registry, configurable parameters
- **Embeddings** — Provider abstraction, caching, batch processing
- **Vector DB** — Backend abstraction, metadata filtering, persistence

### 4. Observability & Evaluation
- **Metrics** — RAGAS, DeepEval, custom metrics
- **Monitoring** — LangSmith, MLflow, W&B
- **Profiling** — Latency, tokens, errors

## Design Patterns

- **Factory Pattern** — `get_loader()`, `get_chunker()`, `get_embedder()` etc.
- **Strategy Pattern** — Retrieval, chunking, embedding strategies
- **Adapter Pattern** — Vector DB, LLM, embedding providers
- **Registry Pattern** — Plugin-based component registration
- **Dependency Injection** — Components receive dependencies via constructors

## Data Flow

```
Document → Ingest → Chunk → Embed → Index → [Vector DB]
                                                    ↓
User Query → Retrieve → Rerank → Context → LLM → Answer
                                        → Evaluate → Report
```
