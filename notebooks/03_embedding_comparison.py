# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
# ---
# %% [markdown]
# # Embedding Model Comparison
# 
# Compare embedding models on retrieval quality metrics.

# %%
import sys
sys.path.insert(0, "..")

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from app.embeddings import HuggingFaceEmbedder

# Test queries and relevant passages
test_cases = [
    {
        "query": "What is the Transformer architecture?",
        "relevant": "The Transformer is a neural network architecture that uses self-attention mechanisms to process sequential data in parallel, introduced in the paper 'Attention is All You Need'.",
        "irrelevant": "The weather today is sunny with a chance of rain in the afternoon."
    },
    {
        "query": "How does transfer learning work?",
        "relevant": "Transfer learning involves taking a pre-trained model trained on a large dataset and fine-tuning it on a smaller, task-specific dataset.",
        "irrelevant": "Python is a programming language commonly used for web development and data analysis."
    },
]

# %%
models_to_test = [
    ("MiniLM", HuggingFaceEmbedder(model_name="sentence-transformers/all-MiniLM-L6-v2", dimension=384)),
    ("BGE Small", HuggingFaceEmbedder(model_name="BAAI/bge-small-en", dimension=384)),
]

# %% [markdown]
# ## Compare Embedding Quality

# %%
for model_name, embedder in models_to_test:
    print(f"\n{'='*50}")
    print(f"Model: {model_name}")
    print(f"{'='*50}")
    
    for case in test_cases:
        query_emb = embedder.embed_text(case["query"])
        relevant_emb = embedder.embed_text(case["relevant"])
        irrelevant_emb = embedder.embed_text(case["irrelevant"])
        
        rel_sim = cosine_similarity([query_emb], [relevant_emb])[0][0]
        irr_sim = cosine_similarity([query_emb], [irrelevant_emb])[0][0]
        
        print(f"\n  Query: {case['query'][:50]}...")
        print(f"  Relevant similarity: {rel_sim:.4f}")
        print(f"  Irrelevant similarity: {irr_sim:.4f}")
        print(f"  Margin: {rel_sim - irr_sim:.4f}")

# %% [markdown]
# ## Batch Embedding Performance

# %%
import time

texts = [f"This is test document number {i} for embedding benchmarking." for i in range(100)]

for model_name, embedder in models_to_test:
    start = time.time()
    embeddings = embedder.embed_texts(texts)
    elapsed = time.time() - start
    print(f"\n{model_name}: {len(texts)} texts in {elapsed:.2f}s ({elapsed/len(texts)*1000:.1f}ms each)")

# %% [markdown]
# ## Summary
# - MiniLM: Fast, good general purpose (384d)
# - BGE Small: Good for retrieval tasks (384d)
# - BGE Large: Best quality, slower (1024d)
# - OpenAI: Best quality via API (256d-1536d)
# - Trade-off: quality vs speed vs cost
