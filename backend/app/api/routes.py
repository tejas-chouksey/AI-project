"""FastAPI REST endpoints wrapping BudgetQAService and ingestion."""

from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.schemas import (
    AskRequest,
    AskResponse,
    DocumentStatusItem,
    SearchResponse,
    SystemStatusResponse,
)
from app.config.settings import Settings, get_settings
from app.ingestion.catalog import get_documents_by_tier
from app.services.qa_service import BudgetQAService, IndexSummary

router = APIRouter(prefix="/api", tags=["budget-rag"])

_service_instance: BudgetQAService | None = None


def get_qa_service(settings: Settings = Depends(get_settings)) -> BudgetQAService:
    """Return a singleton BudgetQAService instance for API handlers."""
    global _service_instance
    if _service_instance is None:
        _service_instance = BudgetQAService(settings=settings)
    return _service_instance


@router.get("/health")
def health_check() -> dict[str, str]:
    """Basic liveness probe."""
    return {"status": "ok"}


@router.get("/status", response_model=SystemStatusResponse)
def system_status(
    settings: Settings = Depends(get_settings),
    service: BudgetQAService = Depends(get_qa_service),
) -> SystemStatusResponse:
    """Return active LLM/embedding configuration and document readiness."""
    docs = []
    for spec in get_documents_by_tier(max_tier=1):
        raw_exists = (settings.raw_data_dir / spec.filename).exists()
        processed_exists = (settings.processed_data_dir / f"{spec.doc_id}.json").exists()
        docs.append(
            DocumentStatusItem(
                doc_id=spec.doc_id,
                title=spec.title,
                filename=spec.filename,
                doc_type=spec.doc_type,
                financial_year=spec.financial_year,
                source_url=spec.url,
                is_downloaded=raw_exists,
                is_processed=processed_exists,
            )
        )

    return SystemStatusResponse(
        app_name=settings.app_name,
        llm_provider=settings.llm_provider,
        llm_model=settings.llm_model,
        embedding_model=settings.embedding_model,
        indexed_vectors=service.vector_store.count(),
        documents=docs,
    )


@router.get("/search", response_model=SearchResponse)
def search_documents(
    q: str = Query(..., min_length=1, max_length=500),
    k: int = Query(default=5, ge=1, le=15),
    doc_type: str | None = Query(default=None),
    service: BudgetQAService = Depends(get_qa_service),
) -> SearchResponse:
    """Run hybrid retrieval without calling an LLM."""
    citations = service.search_only(query=q, k=k, doc_type=doc_type)
    return SearchResponse(query=q, citations=citations)


@router.post("/ask", response_model=AskResponse)
def ask_question(
    payload: AskRequest,
    service: BudgetQAService = Depends(get_qa_service),
) -> AskResponse:
    """Answer a budget question using the LangGraph RAG workflow."""
    if service.vector_store.count() == 0:
        raise HTTPException(
            status_code=400,
            detail="Vector store is empty. Run indexing before asking questions.",
        )

    result = service.ask(
        question=payload.question,
        thread_id=payload.thread_id,
        doc_type=payload.doc_type,
        financial_year=payload.financial_year,
    )
    return AskResponse(**result.model_dump())


@router.post("/index", response_model=IndexSummary)
def reindex_corpus(
    reset: bool = False,
    service: BudgetQAService = Depends(get_qa_service),
) -> IndexSummary:
    """Chunk processed documents and upsert embeddings into ChromaDB."""
    return service.index_documents(reset=reset)
