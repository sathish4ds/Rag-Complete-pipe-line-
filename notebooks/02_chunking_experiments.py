# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
# ---
# %% [markdown]
# # Chunking Strategy Comparison
# 
# Compare all 6 chunking strategies on sample documents.

# %%
import sys
sys.path.insert(0, "..")

from langchain_core.documents import Document
from app.chunking import (
    FixedChunker, RecursiveChunker, SemanticChunker,
    PageWiseChunker, SectionAwareChunker, SlidingWindowChunker,
    get_chunker, list_chunkers
)

# Sample text for chunking
sample_text = """
# Introduction to Artificial Intelligence

Artificial Intelligence (AI) is a broad field of computer science.

## Machine Learning

Machine learning is a subset of AI that enables systems to learn.

### Supervised Learning

Supervised learning uses labeled training data to train models.

### Unsupervised Learning

Unsupervised learning finds patterns in unlabeled data.

## Deep Learning

Deep learning uses neural networks with multiple layers.

### Neural Networks

Neural networks are inspired by biological neurons.

### Training Process

Training involves forward propagation and backpropagation.

## Natural Language Processing

NLP deals with interaction between computers and human language.

### Transformers

The Transformer architecture revolutionized NLP in 2017.

### BERT

BERT introduced bidirectional pre-training for language understanding.

### GPT

GPT models excel at text generation tasks.
""".strip()

# %%
documents = [Document(page_content=sample_text, metadata={"source": "ai_intro.txt", "page": 1})]

# %% [markdown]
# ## Compare All Chunking Strategies

# %%
chunkers = {
    "fixed": FixedChunker(chunk_size=200, chunk_overlap=50),
    "recursive": RecursiveChunker(chunk_size=200, chunk_overlap=50),
    "page": PageWiseChunker(),
    "section": SectionAwareChunker(chunk_size=500),
    "sliding": SlidingWindowChunker(chunk_size=200, chunk_overlap=50),
}

for name, chunker in chunkers.items():
    chunks = chunker.chunk(documents)
    stats = chunker.get_chunk_stats(documents)
    print(f"\n{'='*50}")
    print(f"{name.upper()} CHUNKER")
    print(f"{'='*50}")
    print(f"  Chunks: {stats['total_chunks']}")
    print(f"  Avg size: {stats['avg_chunk_size']:.0f} chars")
    print(f"  Min: {stats['min_chunk_size']}, Max: {stats['max_chunk_size']}")
    for i, chunk in enumerate(chunks):
        print(f"\n  Chunk {i+1} ({len(chunk.page_content)} chars):")
        print(f"    {chunk.page_content[:100]}...")

# %% [markdown]
# ## Comparison Summary

# %%
print("\n\nCHUNKING COMPARISON SUMMARY")
print("="*60)
print(f"{'Strategy':<15} {'Chunks':<8} {'Avg Size':<12} {'Best For':<25}")
print("-"*60)
print(f"{'Fixed':<15} {'-':<8} {'-':<12} {'Uniform size, predictable':<25}")
print(f"{'Recursive':<15} {'-':<8} {'-':<12} {'Natural boundaries, general':<25}")
print(f"{'Semantic':<15} {'-':<8} {'-':<12} {'Topic-aware splitting':<25}")
print(f"{'Page Wise':<15} {'-':<8} {'-':<12} {'Page-preserving PDFs':<25}")
print(f"{'Section':<15} {'-':<8} {'-':<12} {'Markdown/structured docs':<25}")
print(f"{'Sliding':<15} {'-':<8} {'-':<12} {'Overlapping windows':<25}")

# %% [markdown]
# ### Key Takeaways
# - **RecursiveChunker**: Best general-purpose chunker
# - **SemanticChunker**: Best for topic-coherent chunks (requires embeddings)
# - **SectionAwareChunker**: Best for markdown/structured documents
# - **SlidingWindowChunker**: Best for maximum context preservation
