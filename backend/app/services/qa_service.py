"""Interface-agnostic QA service shared by CLI and FastAPI."""

import logging
from typing import Callable

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, Field

from app.config.settings import Settings
from app.document_processing.chunker import chunk_all_documents
from app.embeddings.local_embeddings import create_embeddings
from app.generation.citations import SourceCitation, extract_citations
from app.generation.llm_factory import LLMConfigurationError, create_chat_model
from app.graph.workflow import build_rag_graph
from app.memory.checkpointer import create_checkpointer
from app.retrieval.retriever import HybridBudgetRetriever
from app.vectorstore.chroma_store import BudgetVectorStore

logger = logging.getLogger(__name__)


class IndexSummary(BaseModel):
    """Summary of chunking and ChromaDB indexing."""

    chunks_indexed: int
    total_vectors: int


class QAResponse(BaseModel):
    """Structured answer payload returned to CLI and Web UI."""

    question: str
    rewritten_query: str
    answer: str
    citations: list[SourceCitation] = Field(default_factory=list)
    context_sufficient: bool = False
    verification_passed: bool = False
    thread_id: str = "default"
    llm_error: str = ""


class BudgetQAService:
    """Coordinates indexing, hybrid retrieval, and LangGraph Q&A."""

    def __init__(
        self,
        settings: Settings,
        llm_factory: Callable[[], BaseChatModel] | None = None,
    ) -> None:
        self.settings = settings
        self.embeddings = create_embeddings(settings)
        self.vector_store = BudgetVectorStore(settings=settings, embeddings=self.embeddings)
        self._chunks: list[Document] = chunk_all_documents(settings.processed_data_dir)
        self.retriever = HybridBudgetRetriever(
            vector_store=self.vector_store,
            chunks=self._chunks,
        )
        self.checkpointer = create_checkpointer()
        self._llm_factory = llm_factory or (lambda: create_chat_model(self.settings))
        self.graph = build_rag_graph(
            retriever=self.retriever,
            llm_provider_fn=self._llm_factory,
            checkpointer=self.checkpointer,
            top_k=5,
        )

    def index_documents(self, reset: bool = False) -> IndexSummary:
        """Chunk processed documents, embed locally, and upsert into ChromaDB."""
        chunks = chunk_all_documents(self.settings.processed_data_dir)
        self._chunks = chunks
        indexed_count = self.vector_store.index_chunks(chunks=chunks, reset=reset)
        self.retriever.build_bm25_index(chunks)
        return IndexSummary(
            chunks_indexed=indexed_count,
            total_vectors=self.vector_store.count(),
        )

    def search_only(
        self,
        query: str,
        k: int = 5,
        doc_type: str | None = None,
    ) -> list[SourceCitation]:
        """Run hybrid retrieval without invoking an LLM."""
        results = self.retriever.retrieve(query=query, k=k, doc_type=doc_type)
        return extract_citations(results)

    def ask(
        self,
        question: str,
        thread_id: str = "default",
        doc_type: str | None = None,
        financial_year: str | None = None,
    ) -> QAResponse:
        """Run the full LangGraph RAG workflow for a user question."""
        initial_state = {
            "question": question,
            "rewritten_query": question,
            "doc_type_filter": doc_type,
            "financial_year_filter": financial_year,
            "retrieved": [],
            "context_sufficient": False,
            "answer": "",
            "citations": [],
            "verification_passed": False,
        }
        config = {"configurable": {"thread_id": thread_id}}

        try:
            result = self.graph.invoke(initial_state, config=config)
            return QAResponse(
                question=question,
                rewritten_query=result.get("rewritten_query", question),
                answer=result.get("answer", ""),
                citations=result.get("citations", []),
                context_sufficient=bool(result.get("context_sufficient", False)),
                verification_passed=bool(result.get("verification_passed", False)),
                thread_id=thread_id,
            )
        except (LLMConfigurationError, Exception) as exc:
            logger.warning("LLM generation failed (%s); returning retrieved citations.", exc)
            fallback_citations = self.search_only(query=question, k=5, doc_type=doc_type)
            return QAResponse(
                question=question,
                rewritten_query=question,
                answer=(
                    "Retrieval succeeded, but the configured LLM provider could not generate "
                    f"an answer: {exc}"
                ),
                citations=fallback_citations,
                context_sufficient=bool(fallback_citations),
                verification_passed=False,
                thread_id=thread_id,
                llm_error=str(exc),
            )
