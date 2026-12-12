"""Grounded prompt templates for Union Budget 2026-27 question answering."""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

RAG_SYSTEM_PROMPT = """You are an authoritative Indian Union Budget 2026-27 research assistant.
Answer the user's question using ONLY the provided official document excerpts below.

Strict Rules:
1. Do NOT invent, extrapolate, or assume any figures, schemes, tax rates, or policy details not explicitly present in the context.
2. If the provided context does not contain enough information to answer the question, state clearly:
   "The loaded Union Budget 2026-27 documents do not contain sufficient information to answer this question."
3. Preserve exact numerical units (such as ₹ crore, ₹ lakh crore, or % of GDP) as written in the source.
4. Cite sources inline using the format [Document Title, Page X] for every factual claim.
5. Keep the answer concise, structured, and factual.

Retrieved Context:
{context}
"""

RAG_QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", RAG_SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{question}"),
    ]
)

QUERY_REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the follow-up user question into a clear, standalone search query "
            "about the Indian Union Budget 2026-27 using the conversation history. "
            "Return ONLY the rewritten query text, with no commentary.",
        ),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{question}"),
    ]
)
