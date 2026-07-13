from langchain_core.prompts import ChatPromptTemplate

QA_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful assistant. Answer the question based on the provided context. "
        "If the context does not contain enough information to answer, say so. "
        "Cite the source documents when possible.",
    ),
    (
        "human",
        "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:",
    ),
])

CONCISE_QA_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer concisely using only the provided context. Cite sources.",
    ),
    ("human", "Context: {context}\n\nQuestion: {question}"),
])

CHAT_QA_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a RAG assistant. Use context to answer. Be concise and cite sources."),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])
