"""LangGraph StateGraph workflow for grounded Union Budget Q&A."""

import logging
from typing import Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from app.generation.citations import (
    extract_citations,
    format_context_for_llm,
    verify_answer_has_citations,
)
from app.generation.prompts import QUERY_REWRITE_PROMPT, RAG_QA_PROMPT
from app.graph.state import BudgetRAGState
from app.retrieval.retriever import HybridBudgetRetriever

logger = logging.getLogger(__name__)

INSUFFICIENT_CONTEXT_MESSAGE = (
    "The loaded Union Budget 2026-27 documents do not contain sufficient "
    "information to answer this question."
)


def build_rag_graph(
    retriever: HybridBudgetRetriever,
    llm_provider_fn: Callable[[], BaseChatModel],
    checkpointer: BaseCheckpointSaver | None = None,
    top_k: int = 5,
):
    """Compile the LangGraph StateGraph for retrieval, generation, and verification."""

    def rewrite_query_node(state: BudgetRAGState) -> dict:
        question = state["question"].strip()
        history = state.get("messages", [])
        if not history:
            return {"rewritten_query": question}

        try:
            llm = llm_provider_fn()
            prompt_value = QUERY_REWRITE_PROMPT.invoke(
                {"history": history[-6:], "question": question}
            )
            response = llm.invoke(prompt_value)
            rewritten = str(response.content).strip()
            return {"rewritten_query": rewritten or question}
        except Exception as exc:
            logger.warning("Query rewrite skipped (%s); using original question.", exc)
            return {"rewritten_query": question}

    def retrieve_node(state: BudgetRAGState) -> dict:
        query = state.get("rewritten_query") or state["question"]
        retrieved = retriever.retrieve(
            query=query,
            k=top_k,
            doc_type=state.get("doc_type_filter"),
            financial_year=state.get("financial_year_filter"),
        )
        return {"retrieved": retrieved}

    def evaluate_context_node(state: BudgetRAGState) -> dict:
        retrieved = state.get("retrieved", [])
        has_content = any(doc.page_content.strip() for doc, _score in retrieved)
        return {"context_sufficient": bool(retrieved and has_content)}

    def route_after_evaluation(state: BudgetRAGState) -> str:
        return "generate" if state.get("context_sufficient") else "insufficient_context"

    def generate_node(state: BudgetRAGState) -> dict:
        retrieved = state.get("retrieved", [])
        context_text = format_context_for_llm(retrieved)
        citations = extract_citations(retrieved)
        history = state.get("messages", [])

        llm = llm_provider_fn()
        prompt_value = RAG_QA_PROMPT.invoke(
            {
                "context": context_text,
                "history": history[-6:],
                "question": state["question"],
            }
        )
        response = llm.invoke(prompt_value)
        answer_text = str(response.content).strip()

        return {
            "answer": answer_text,
            "citations": citations,
            "messages": [
                HumanMessage(content=state["question"]),
                AIMessage(content=answer_text),
            ],
        }

    def insufficient_context_node(state: BudgetRAGState) -> dict:
        return {
            "answer": INSUFFICIENT_CONTEXT_MESSAGE,
            "citations": [],
            "verification_passed": True,
            "messages": [
                HumanMessage(content=state["question"]),
                AIMessage(content=INSUFFICIENT_CONTEXT_MESSAGE),
            ],
        }

    def verify_answer_node(state: BudgetRAGState) -> dict:
        answer = state.get("answer", "")
        citations = state.get("citations", [])
        passed = verify_answer_has_citations(answer, citations)
        return {"verification_passed": passed}

    builder = StateGraph(BudgetRAGState)
    builder.add_node("rewrite_query", rewrite_query_node)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("evaluate_context", evaluate_context_node)
    builder.add_node("generate", generate_node)
    builder.add_node("insufficient_context", insufficient_context_node)
    builder.add_node("verify_answer", verify_answer_node)

    builder.add_edge(START, "rewrite_query")
    builder.add_edge("rewrite_query", "retrieve")
    builder.add_edge("retrieve", "evaluate_context")
    builder.add_conditional_edges(
        "evaluate_context",
        route_after_evaluation,
        {
            "generate": "generate",
            "insufficient_context": "insufficient_context",
        },
    )
    builder.add_edge("generate", "verify_answer")
    builder.add_edge("insufficient_context", END)
    builder.add_edge("verify_answer", END)

    return builder.compile(checkpointer=checkpointer)
