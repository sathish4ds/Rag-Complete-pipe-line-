"""Basic RAG pipeline example."""
from pathlib import Path

from app.chunking import RecursiveChunker
from app.config.settings import settings
from app.embeddings import get_embedder
from app.ingestion import load_document
from app.llm import get_llm
from app.prompts.qa_prompts import QA_PROMPT
from app.retrieval import DenseRetriever
from app.vectordb import get_vectordb


def main():
    # 1. Load document
    sample_path = Path("data/sample_docs/sample.txt")
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    sample_path.write_text("RAG combines retrieval and generation for accurate QA.")
    docs = load_document(sample_path)
    print(f"Loaded: {len(docs)} document(s)")

    # 2. Chunk
    chunker = RecursiveChunker(chunk_size=200, chunk_overlap=50)
    chunks = chunker.chunk(docs)
    print(f"Chunks: {len(chunks)}")

    # 3. Embed & index
    embedder = get_embedder("openai")
    vectordb = get_vectordb(
        "chroma",
        collection_name=settings.chroma_collection_name,
        persist_directory=settings.get_chroma_persist_dir(),
        embedding_function=embedder.to_langchain(),
    )
    vectordb.add_documents(chunks)
    print(f"Indexed: {vectordb.count()} chunks")

    # 4. Retrieve
    retriever = DenseRetriever(vector_store=vectordb, top_k=3)
    results = retriever.retrieve("What is RAG?")
    print(f"Retrieved: {len(results)} results")

    # 5. Generate
    llm = get_llm("openai")
    context = "\n\n".join(d.page_content for d in results)
    prompt = QA_PROMPT.format(context=context, question="What is RAG?")
    answer = llm.generate(prompt)
    print(f"\nAnswer: {answer}")


if __name__ == "__main__":
    main()
