"""LangGraph state schema for the Union Budget 2026-27 RAG workflow."""

from typing import Annotated, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from app.generation.citations import SourceCitation


class BudgetRAGState(TypedDict):
    """Shared workflow state passed between LangGraph nodes."""

    messages: Annotated[list[AnyMessage], add_messages]
    question: str
    rewritten_query: str
    doc_type_filter: str | None
    financial_year_filter: str | None
    retrieved: list[tuple[Document, float]]
    context_sufficient: bool
    answer: str
    citations: list[SourceCitation]
    verification_passed: bool
