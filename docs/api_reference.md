# API Reference

## POST /ingest

Ingest documents into the vector store.

**Request Body:**
```json
{
  "file_paths": ["path/to/doc.pdf"],
  "chunk_strategy": "recursive",
  "chunk_size": 512,
  "chunk_overlap": 128,
  "embedding_model": "text-embedding-3-large",
  "vector_db_type": "chroma"
}
```

**Response:**
```json
{
  "status": "success",
  "num_documents": 5,
  "num_chunks": 23,
  "collection_name": "rag_docs",
  "errors": []
}
```

## POST /query

Execute a RAG query.

**Request Body:**
```json
{
  "query": "What is the main topic?",
  "top_k": 5,
  "retrieval_strategy": "dense",
  "rerank": false,
  "filter": {"source": {"$contains": "annual_report"}}
}
```

**Response:**
```json
{
  "answer": "The main topic is...",
  "documents": [{"content": "...", "metadata": {}, "score": 0.92}],
  "scores": [0.92, 0.85, 0.78],
  "strategy": "dense",
  "latency_ms": 342.15,
  "token_count": 1250
}
```

## POST /evaluate

Evaluate RAG output quality.

## POST /evaluate/benchmark

Benchmark retrieval strategies.

## GET /health

Health check endpoint.
