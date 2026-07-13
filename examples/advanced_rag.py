"""Advanced RAG pipeline with Self-RAG, HyDE, and hybrid search."""
from app.advanced_rag import AdaptiveRAG, CorrectiveRAG, HyDEGenerator, SelfRAG
from app.embeddings import get_embedder
from app.llm import get_llm
from app.retrieval import DenseRetriever, HybridRetriever, BM25Retriever
from app.config.settings import settings
from app.vectordb import get_vectordb


def setup_retrieval():
    embedder = get_embedder("openai")
    vectordb = get_vectordb(
        "chroma",
        collection_name=settings.chroma_collection_name,
        embedding_function=embedder.to_langchain(),
    )
    dense = DenseRetriever(vector_store=vectordb, top_k=10)
    bm25 = BM25Retriever(top_k=10)
    hybrid = HybridRetriever(dense_retriever=dense, sparse_retriever=bm25, top_k=10)
    return hybrid, dense


def main():
    llm = get_llm("openai")
    retriever, dense = setup_retrieval()

    # HyDE: Generate hypothetical document
    hyde = HyDEGenerator(llm)
    hypothetical = hyde.generate("What is transfer learning?")
    print(f"HyDE generated: {hypothetical[:100]}...\n")

    # Self-RAG: Retrieve, check, generate, critique
    self_rag = SelfRAG(retriever=dense, llm=llm, top_k=5)
    result = self_rag.answer("What are the benefits of RAG?")
    print(f"Self-RAG answer: {result['answer'][:200]}...")
    print(f"Supported: {result['is_supported']}\n")

    # Corrective RAG: Fallback to web search if needed
    corrective = CorrectiveRAG(retriever=dense, llm=llm)
    result = corrective.answer("What is the latest AI news?")
    print(f"Corrective RAG: {result['answer'][:200]}...")
    print(f"Web search used: {result.get('web_search_used', False)}\n")

    # Adaptive RAG: Route by complexity
    adaptive = AdaptiveRAG(retriever=retriever, llm=llm)
    for q in ["What is 2+2?", "What is RAG?", "Compare RAG approaches"]:
        result = adaptive.answer(q)
        print(f"[{result['complexity']}] {q[:40]}... → {result['strategy']}")


if __name__ == "__main__":
    main()
