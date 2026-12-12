"""Unit tests for chunking, budget query routing, BM25 hybrid retrieval, and evaluation."""

from langchain_core.documents import Document

from app.document_processing.chunker import (
    _split_large_markdown_table,
    chunk_processed_document,
)
from app.document_processing.models import ExtractedPage, ExtractedTable, ProcessedDocument
from app.evaluation.evaluator import BenchmarkCase, evaluate_retrieval
from app.generation.citations import SourceCitation, verify_answer_has_citations
from app.retrieval.budget_router import analyze_budget_query
from app.retrieval.retriever import HybridBudgetRetriever


class _FakeVectorStore:
    """Minimal in-memory stand-in for BudgetVectorStore."""

    def __init__(self, docs: list[Document]) -> None:
        self.docs = docs

    def similarity_search_with_score(self, query: str, k: int = 5, where=None):
        return [(doc, 0.85) for doc in self.docs[:k]]


def test_split_large_markdown_table_repeats_headers() -> None:
    """Large Markdown tables split by rows should repeat the header on every part."""
    table = (
        "| Ministry | Allocation |\n"
        "| --- | --- |\n"
        "| Defence | 600000 |\n"
        "| Railways | 250000 |\n"
        "| Education | 120000 |"
    )
    parts = _split_large_markdown_table(table, max_chars=75)
    assert len(parts) >= 2
    for part in parts:
        assert part.startswith("| Ministry | Allocation |\n| --- | --- |")


def test_chunk_processed_document_attaches_metadata() -> None:
    """Chunking should preserve doc_id, page_number, and separate narrative/table chunks."""
    doc = ProcessedDocument(
        doc_id="budget_at_a_glance",
        title="Budget at a Glance 2026-27",
        filename="bag1.pdf",
        source_url="https://www.indiabudget.gov.in/doc/Budget_at_Glance/bag1.pdf",
        doc_type="budget_summary",
        financial_year="2026-27",
        source_org="Ministry of Finance",
        total_pages=1,
        pages_with_tables=1,
        pages=[
            ExtractedPage(
                page_number=3,
                text="Fiscal Deficit is estimated at 4.3% of GDP in BE 2026-27.",
                tables=[
                    ExtractedTable(
                        table_index=1,
                        row_count=1,
                        column_count=2,
                        markdown="| Indicator | 2026-27 BE |\n| --- | --- |\n| Fiscal Deficit | 4.3% |",
                    )
                ],
                combined_content="",
                has_tables=True,
            )
        ],
    )

    chunks = chunk_processed_document(doc)
    assert len(chunks) == 2
    assert chunks[0].metadata["content_type"] == "narrative"
    assert chunks[1].metadata["content_type"] == "table"
    assert all(c.metadata["page_number"] == 3 for c in chunks)
    assert all(c.metadata["doc_id"] == "budget_at_a_glance" for c in chunks)


def test_analyze_budget_query_detects_tax_and_fiscal_signals() -> None:
    """Budget router should infer tax_memo for tax queries and budget_summary for deficit."""
    tax_signals = analyze_budget_query("What are the income tax slabs under 115BAC?")
    assert "tax_memo" in tax_signals.preferred_doc_types

    fiscal_signals = analyze_budget_query("What is the fiscal deficit in crore for 2026-27?")
    assert "budget_summary" in fiscal_signals.preferred_doc_types
    assert fiscal_signals.prefer_tables is True


def test_hybrid_retriever_and_evaluation() -> None:
    """Hybrid retriever should rank matching BM25/dense chunks and compute Hit@K/MRR."""
    docs = [
        Document(
            page_content="Fiscal Deficit target for 2026-27 BE is 4.3 percent of GDP.",
            metadata={"chunk_id": "bag:p3:narrative:1", "doc_id": "budget_at_a_glance", "doc_type": "budget_summary", "content_type": "narrative", "page_number": 3},
        ),
        Document(
            page_content="New tax regime under section 115BAC has 5% slab from 4 lakh to 8 lakh.",
            metadata={"chunk_id": "memo:p4:narrative:1", "doc_id": "finance_bill_memo", "doc_type": "tax_memo", "content_type": "narrative", "page_number": 4},
        ),
    ]
    retriever = HybridBudgetRetriever(vector_store=_FakeVectorStore(docs), chunks=docs)
    report = evaluate_retrieval(
        retriever,
        cases=[
            BenchmarkCase(
                question="What is the Fiscal Deficit target for 2026-27?",
                expected_doc_id="budget_at_a_glance",
            ),
            BenchmarkCase(
                question="What is the tax slab under section 115BAC?",
                expected_doc_id="finance_bill_memo",
            ),
        ],
        k=2,
    )
    assert report.total_cases == 2
    assert report.hit_rate == 1.0
    assert report.mrr >= 0.5


def test_verify_answer_has_citations() -> None:
    """Citation verifier should accept cited answers and explicit refusals."""
    cite = SourceCitation(
        doc_id="bag1",
        title="Budget at a Glance 2026-27",
        filename="bag1.pdf",
        page_number=3,
        content_type="narrative",
        score=0.9,
        snippet="Fiscal deficit 4.3%",
    )
    assert verify_answer_has_citations("Fiscal deficit is 4.3% [Budget at a Glance, Page 3].", [cite]) is True
    assert verify_answer_has_citations("The loaded Union Budget 2026-27 documents do not contain sufficient information.", []) is True
    assert verify_answer_has_citations("Unsupported claim with no citations.", []) is False
