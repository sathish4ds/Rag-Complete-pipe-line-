# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
# ---
# %% [markdown]
# # End-to-End RAG Pipeline
# 
# Complete pipeline from document ingestion to question answering.

# %%
import sys
sys.path.insert(0, "..")

from pathlib import Path
import tempfile
from app.ingestion import load_document
from app.chunking import RecursiveChunker
from app.embeddings import HuggingFaceEmbedder
from app.vectordb import ChromaClient
from app.retrieval import DenseRetriever
from app.llm import OpenAIClient
from app.prompts.qa_prompts import QA_PROMPT

# %% [markdown]
# ## Step 1: Create Sample Document

# %%
doc_content = """
# RAG System Documentation

## Overview
Retrieval-Augmented Generation (RAG) combines retrieval and generation for accurate QA.

## Components
1. **Ingestion**: Load and parse documents (PDF, DOCX, TXT, etc.)
2. **Chunking**: Split documents into manageable pieces
3. **Embedding**: Convert text to vector representations
4. **Vector DB**: Store and search embeddings efficiently
5. **Retrieval**: Find relevant documents for a query
6. **Generation**: LLM produces answers from retrieved context

## Benefits
- Grounded in source documents
- Reduces hallucinations
- Handles knowledge updates easily
- Supports multiple document formats
"""

with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False) as f:
    f.write(doc_content)
    tmp_path = f.name

# %%
docs = load_document(tmp_path)
print(f"Loaded document: {len(docs)} section(s)")

# %%
chunker = RecursiveChunker(chunk_size=200, chunk_overlap=50)
chunks = chunker.chunk(docs)
print(f"Created {len(chunks)} chunks")

# %%
embedder = HuggingFaceEmbedder(model_name="sentence-transformers/all-MiniLM-L6-v2", dimension=384)
with tempfile.TemporaryDirectory() as tmpdir:
    vectordb = ChromaClient(
        collection_name="e2e_demo",
        persist_directory=tmpdir,
        embedding_function=embedder.to_langchain(),
    )
    vectordb.add_documents(chunks)
    retriever = DenseRetriever(vector_store=vectordb, top_k=3)
    
    query = "What are the main components of RAG?"
    retrieved = retriever.retrieve(query)
    context = "\n\n".join(d.page_content for d in retrieved)
    
    print(f"\nQuery: {query}")
    print(f"Retrieved {len(retrieved)} chunks")
    print(f"\n--- Context ---\n{context[:300]}...")
    print(f"\nPipeline complete! Ready for LLM generation.")

# %% [markdown]
# ## Summary
# The end-to-end pipeline demonstrates:
# 1. Document loading and parsing
# 2. Chunking with configurable strategy
# 3. Embedding generation and caching
# 4. Vector store indexing
# 5. Retrieval with relevance scoring
# 6. Context assembly for LLM prompting

Path(tmp_path).unlink(missing_ok=True)
