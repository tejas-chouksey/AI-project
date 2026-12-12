"""Integration tests for LangGraph workflow, InMemorySaver, and FastAPI routes."""

from pathlib import Path

from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from app.api.routes import get_qa_service
from app.api.server import create_app
from app.config.settings import Settings
from app.graph.workflow import INSUFFICIENT_CONTEXT_MESSAGE, build_rag_graph
from app.memory.checkpointer import create_checkpointer
from app.retrieval.retriever import HybridBudgetRetriever


class _EmptyVectorStore:
    def count(self) -> int:
        return 1

    def similarity_search_with_score(self, query: str, k: int = 5, where=None):
        return []


class _SampleVectorStore:
    def __init__(self, docs: list[Document]) -> None:
        self.docs = docs

    def count(self) -> int:
        return len(self.docs)

    def similarity_search_with_score(self, query: str, k: int = 5, where=None):
        return [(doc, 0.9) for doc in self.docs[:k]]


def test_langgraph_routes_to_insufficient_context_when_empty() -> None:
    """When retrieval returns no chunks, graph should route to safe refusal."""
    retriever = HybridBudgetRetriever(vector_store=_EmptyVectorStore(), chunks=[])
    fake_llm = GenericFakeChatModel(messages=iter([AIMessage(content="Should not be called")]))
    graph = build_rag_graph(
        retriever=retriever,
        llm_provider_fn=lambda: fake_llm,
        checkpointer=create_checkpointer(),
    )

    result = graph.invoke(
        {
            "question": "What is the Mars budget?",
            "rewritten_query": "What is the Mars budget?",
            "doc_type_filter": None,
            "financial_year_filter": None,
            "retrieved": [],
            "context_sufficient": False,
            "answer": "",
            "citations": [],
            "verification_passed": False,
        },
        config={"configurable": {"thread_id": "t-empty"}},
    )

    assert result["context_sufficient"] is False
    assert result["answer"] == INSUFFICIENT_CONTEXT_MESSAGE
    assert result["verification_passed"] is True


def test_langgraph_generates_cited_answer_and_persists_thread_history() -> None:
    """LangGraph should generate grounded answer, attach citations, and save history."""
    docs = [
        Document(
            page_content="Fiscal deficit for 2026-27 BE is 4.3% of GDP.",
            metadata={
                "chunk_id": "bag:p3:narrative:1",
                "doc_id": "budget_at_a_glance",
                "title": "Budget at a Glance 2026-27",
                "filename": "bag1.pdf",
                "doc_type": "budget_summary",
                "content_type": "narrative",
                "page_number": 3,
                "source_url": "https://www.indiabudget.gov.in/doc/Budget_at_Glance/bag1.pdf",
            },
        )
    ]
    retriever = HybridBudgetRetriever(vector_store=_SampleVectorStore(docs), chunks=docs)
    fake_llm = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(content="The Fiscal Deficit target for 2026-27 is 4.3% of GDP [Budget at a Glance 2026-27, Page 3]."),
            ]
        )
    )
    checkpointer = create_checkpointer()
    graph = build_rag_graph(
        retriever=retriever,
        llm_provider_fn=lambda: fake_llm,
        checkpointer=checkpointer,
    )

    config = {"configurable": {"thread_id": "t-history"}}
    result = graph.invoke(
        {
            "question": "What is the fiscal deficit?",
            "rewritten_query": "What is the fiscal deficit?",
            "doc_type_filter": None,
            "financial_year_filter": None,
            "retrieved": [],
            "context_sufficient": False,
            "answer": "",
            "citations": [],
            "verification_passed": False,
        },
        config=config,
    )

    assert result["context_sufficient"] is True
    assert result["verification_passed"] is True
    assert len(result["citations"]) == 1
    assert result["citations"][0].page_number == 3

    saved_state = graph.get_state(config)
    assert len(saved_state.values["messages"]) == 2


def test_fastapi_health_and_search_endpoints(tmp_path: Path) -> None:
    """FastAPI endpoints should respond cleanly with mocked QAService."""

    class _StubService:
        def __init__(self) -> None:
            self.vector_store = _SampleVectorStore([])

        def search_only(self, query: str, k: int = 5, doc_type=None):
            return []

    app = create_app()
    app.dependency_overrides[get_qa_service] = lambda: _StubService()
    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    search = client.get("/api/search", params={"q": "fiscal deficit"})
    assert search.status_code == 200
    assert search.json()["query"] == "fiscal deficit"
