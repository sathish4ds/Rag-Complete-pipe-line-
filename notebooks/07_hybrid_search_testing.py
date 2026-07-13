# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
# ---
# %% [markdown]
# # Hybrid Search Testing
# 
# Tune alpha weighting between dense and sparse retrieval.

# %%
import sys
sys.path.insert(0, "..")

from langchain_core.documents import Document
from app.retrieval import DenseRetriever, BM25Retriever, HybridRetriever
from app.embeddings import HuggingFaceEmbedder
from app.vectordb import ChromaClient
import tempfile

# %%
documents = [
    Document(page_content="The quick brown fox jumps over the lazy dog.", metadata={"id": "1"}),
    Document(page_content="Machine learning models learn patterns from data.", metadata={"id": "2"}),
    Document(page_content="Python is great for data science and machine learning.", metadata={"id": "3"}),
    Document(page_content="The fox is a clever animal that adapts to environments.", metadata={"id": "4"}),
]

embedder = HuggingFaceEmbedder(model_name="sentence-transformers/all-MiniLM-L6-v2", dimension=384)
with tempfile.TemporaryDirectory() as tmpdir:
    vectordb = ChromaClient(
        collection_name="hybrid_test",
        persist_directory=tmpdir,
        embedding_function=embedder.to_langchain(),
    )
    vectordb.add_documents(documents)
    
    dense = DenseRetriever(vector_store=vectordb, top_k=4)
    bm25 = BM25Retriever(top_k=4)
    bm25.index_documents(documents)
    
    query = "fox and machine learning"
    
    for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
        hybrid = HybridRetriever(dense_retriever=dense, sparse_retriever=bm25, top_k=4, alpha=alpha)
        results = hybrid.retrieve_with_scores(query)
        print(f"\nalpha={alpha:.2f} (0=BM25 only, 1=dense only):")
        for doc, score in results:
            print(f"  {score:.4f} | {doc.page_content[:60]}")
    
    print("\n\nOptimal alpha depends on your data:")
    print("  - α=0.3: More lexical (good for exact matches)")
    print("  - α=0.5: Balanced (good general purpose)")
    print("  - α=0.7: More semantic (good for conceptual queries)")
