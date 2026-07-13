from langchain_core.prompts import ChatPromptTemplate

RELEVANCE_CHECK_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Rate the relevance of the following document to the question on a scale "
        "of 1-5. Respond with only the number.",
    ),
    ("human", "Question: {question}\n\nDocument: {document}\n\nRelevance score:"),
])

WEB_SEARCH_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "The provided documents are not sufficient to answer the question. "
        "Rephrase the question as a web search query.",
    ),
    ("human", "Original question: {question}\n\nWeb search query:"),
])

ANSWER_CORRECTION_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "The previous answer may contain errors or be incomplete. Given the "
        "additional context, provide a corrected and complete answer.",
    ),
    (
        "human",
        "Original question: {question}\n\nPrevious answer: {previous_answer}\n\nAdditional context: {new_context}\n\nCorrected answer:",
    ),
])
