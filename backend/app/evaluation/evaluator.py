"""Retrieval evaluation harness for Union Budget 2026-27 benchmark queries."""

from pydantic import BaseModel

from app.retrieval.retriever import HybridBudgetRetriever


class BenchmarkCase(BaseModel):
    """A single retrieval evaluation question and expected source document."""

    question: str
    expected_doc_id: str


class EvaluationReport(BaseModel):
    """Aggregate retrieval metrics across benchmark queries."""

    total_cases: int
    hit_rate: float
    mrr: float


DEFAULT_BENCHMARK_CASES: list[BenchmarkCase] = [
    BenchmarkCase(
        question="What is the Fiscal Deficit target as a percentage of GDP for 2026-27?",
        expected_doc_id="budget_at_a_glance",
    ),
    BenchmarkCase(
        question="What are the income tax slabs under section 115BAC?",
        expected_doc_id="finance_bill_memo",
    ),
    BenchmarkCase(
        question="What is the outlay for Biopharma SHAKTI and public capex in 2026-27?",
        expected_doc_id="budget_speech",
    ),
    BenchmarkCase(
        question="What does the FRBM Macro-Economic Framework Statement say about GDP growth?",
        expected_doc_id="frbm_statements",
    ),
]


def evaluate_retrieval(
    retriever: HybridBudgetRetriever,
    cases: list[BenchmarkCase] | None = None,
    k: int = 5,
) -> EvaluationReport:
    """Compute Hit@K and Mean Reciprocal Rank (MRR) over benchmark questions."""
    eval_cases = cases or DEFAULT_BENCHMARK_CASES
    if not eval_cases:
        return EvaluationReport(total_cases=0, hit_rate=0.0, mrr=0.0)

    hits = 0
    reciprocal_ranks: list[float] = []

    for case in eval_cases:
        results = retriever.retrieve(query=case.question, k=k)
        rank_found = 0
        for idx, (doc, _score) in enumerate(results, start=1):
            if doc.metadata.get("doc_id") == case.expected_doc_id:
                rank_found = idx
                break

        if rank_found > 0:
            hits += 1
            reciprocal_ranks.append(1.0 / rank_found)
        else:
            reciprocal_ranks.append(0.0)

    total = len(eval_cases)
    return EvaluationReport(
        total_cases=total,
        hit_rate=round(hits / total, 4),
        mrr=round(sum(reciprocal_ranks) / total, 4),
    )
