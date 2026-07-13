# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
# ---
# %% [markdown]
# # Retrieval Strategy Benchmark
# 
# Compare dense, sparse, and hybrid retrieval approaches.

# %%
import sys
sys.path.insert(0, "..")

import time
import numpy as np
from langchain_core.documents import Document
from app.retrieval import (
    DenseRetriever, BM25Retriever, HybridRetriever,
    RetrievalPipeline
)
from app.embeddings import HuggingFaceEmbedder
from app.vectordb import ChromaClient
import tempfile

# %% [markdown]
# ## Setup Test Collection

# %%
documents = [
    Document(page_content="The Transformer architecture uses self-attention for parallel processing.", metadata={"id": "1"}),
    Document(page_content="BERT enables bidirectional language understanding through masked language modeling.", metadata={"id": "2"}),
    Document(page_content="GPT models generate text using autoregressive decoding.", metadata={"id": "3"}),
    Document(page_content="Transfer learning adapts pre-trained models to new tasks.", metadata={"id": "4"}),
    Document(page_content="Neural networks consist of layers of interconnected neurons.", metadata={"id": "5"}),
]
queries = ["What is Transformer?", "How does BERT work?", "What is transfer learning?"]

# %%
embedder = HuggingFaceEmbedder(model_name="sentence-transformers/all-MiniLM-L6-v2", dimension=384)

with tempfile.TemporaryDirectory() as tmpdir:
    vectordb = ChromaClient(
        collection_name="benchmark",
        persist_directory=tmpdir,
        embedding_function=embedder.to_langchain(),
    )
    vectordb.add_documents(documents)
    
    dense = DenseRetriever(vector_store=vectordb, top_k=3)
    bm25 = BM25Retriever(top_k=3)
    bm25.index_documents(documents)
    hybrid = HybridRetriever(dense_retriever=dense, sparse_retriever=bm25, top_k=3)
    
    for name, retriever in [("Dense", dense), ("BM25", bm25), ("Hybrid", hybrid)]:
        print(f"\n{'='*40}")
        print(f"  {name} RETRIEVER")
        print(f"{'='*40}")
        total_time = 0
        for q in queries:
            start = time.time()
            docs = retriever.retrieve(q)
            elapsed = time.time() - start
            total_time += elapsed
            print(f"  Query: {q[:30]}... | Results: {len(docs)} | Time: {elapsed*1000:.1f}ms")
            for d in docs:
                print(f"    - {d.page_content[:80]}...")

# %% [markdown]
# ## Summary
# - **Dense**: Best semantic understanding, needs vector DB
# - **BM25**: Fast lexical matching, no setup needed
# - **Hybrid**: Best overall, combines both strengths
# - **MultiQuery**: Best for complex queries
# - **ContextCompression**: Best for reducing noise
