# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
# ---
# %% [markdown]
# # Reranker Testing
# 
# Evaluate cross-encoder reranking performance.

# %%
import sys
sys.path.insert(0, "..")

import time
from langchain_core.documents import Document
from app.reranking import CrossEncoderReranker, RerankingPipeline
from app.retrieval import DenseRetriever, BM25Retriever

# %% [markdown]
# ## Create Test Documents

# %%
all_docs = [
    Document(page_content="Python is a high-level programming language.", metadata={"id": "1"}),
    Document(page_content="Machine learning enables computers to learn from data.", metadata={"id": "2"}),
    Document(page_content="The Transformer architecture revolutionized NLP.", metadata={"id": "3"}),
    Document(page_content="Deep learning uses neural networks with multiple layers.", metadata={"id": "4"}),
    Document(page_content="Natural language processing deals with text understanding.", metadata={"id": "5"}),
    Document(page_content="Computer vision focuses on image understanding.", metadata={"id": "6"}),
    Document(page_content="Reinforcement learning trains agents through rewards.", metadata={"id": "7"}),
    Document(page_content="Data preprocessing is crucial for model performance.", metadata={"id": "8"}),
]

# %%
reranker = CrossEncoderReranker(
    model_name="cross-encoder/ms-marco-MiniLM-L-4-v2",
    top_k=3,
    device="cpu",
)

# %%
query = "What is deep learning?"
start = time.time()
reranked = reranker.rerank_with_scores(query, all_docs)
elapsed = time.time() - start

print(f"Query: {query}")
print(f"Reranking time: {elapsed*1000:.1f}ms")
print(f"\nTop results:")
for doc, score in reranked:
    print(f"  Score: {score:.4f} | {doc.page_content}")

# %% [markdown]
# ## Rerank Lift Analysis
# Reranking typically improves precision@k by 10-30%.

# %%
print("\nReranking Benefit: Retrieve top-20 -> Rerank -> top-5")
print("- Without reranker: First-pass retrieval scores")
print("- With reranker: Cross-encoder relevance scores")
print("- Lift: More accurate ranking, better final answers")
