"""Pydantic request and response schemas for the FastAPI backend."""

from pydantic import BaseModel, Field

from app.generation.citations import SourceCitation


class AskRequest(BaseModel):
    """Payload for asking a Union Budget 2026-27 question."""

    question: str = Field(..., min_length=1, max_length=2000)
    thread_id: str = Field(default="web-default", min_length=1, max_length=100)
    doc_type: str | None = Field(default=None)
    financial_year: str | None = Field(default=None)


class AskResponse(BaseModel):
    """Structured answer and citation payload for the web UI."""

    question: str
    rewritten_query: str
    answer: str
    citations: list[SourceCitation] = Field(default_factory=list)
    context_sufficient: bool
    verification_passed: bool
    thread_id: str
    llm_error: str = ""


class DocumentStatusItem(BaseModel):
    """Metadata and local readiness for an official budget document."""

    doc_id: str
    title: str
    filename: str
    doc_type: str
    financial_year: str
    source_url: str
    is_downloaded: bool
    is_processed: bool


class SystemStatusResponse(BaseModel):
    """Operational status returned to the web UI header and corpus drawer."""

    app_name: str
    llm_provider: str
    llm_model: str
    embedding_model: str
    indexed_vectors: int
    documents: list[DocumentStatusItem]


class SearchResponse(BaseModel):
    """Pure retrieval results without LLM generation."""

    query: str
    citations: list[SourceCitation]
