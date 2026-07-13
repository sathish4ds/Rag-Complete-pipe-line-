from langchain_core.prompts import ChatPromptTemplate

HYDE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Write a hypothetical document that would be the perfect answer to the "
        "following question. The document should be detailed, factual, and directly "
        "address the question.",
    ),
    ("human", "Question: {question}"),
])

HYDE_CONCISE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Write a short paragraph that would be an ideal answer to the question.",
    ),
    ("human", "Question: {question}"),
])
