"""Catalog of official Indian Union Budget 2026-27 PDF documents."""

from pydantic import BaseModel, Field


class BudgetDocumentSpec(BaseModel):
    """Metadata specification for an official Union Budget document."""

    doc_id: str
    title: str
    filename: str
    url: str
    fallback_urls: list[str] = Field(default_factory=list)
    doc_type: str
    financial_year: str = "2026-27"
    source_org: str = "Ministry of Finance, Government of India"
    tier: int = 1


TIER_1_DOCUMENTS: list[BudgetDocumentSpec] = [
    BudgetDocumentSpec(
        doc_id="budget_speech",
        title="Budget Speech 2026-27",
        filename="budget_speech.pdf",
        url="https://www.indiabudget.gov.in/doc/budget_speech.pdf",
        doc_type="speech",
        tier=1,
    ),
    BudgetDocumentSpec(
        doc_id="finance_bill_memo",
        title="Memorandum Explaining the Provisions in the Finance Bill, 2026",
        filename="memo.pdf",
        url="https://www.indiabudget.gov.in/doc/memo.pdf",
        doc_type="tax_memo",
        tier=1,
    ),
    BudgetDocumentSpec(
        doc_id="budget_at_a_glance",
        title="Budget at a Glance 2026-27",
        filename="bag1.pdf",
        url="https://www.indiabudget.gov.in/doc/Budget_at_Glance/bag1.pdf",
        fallback_urls=[
            "https://www.indiabudget.gov.in/budget2026-27/ub/eb/budget_at_a_glance.pdf"
        ],
        doc_type="budget_summary",
        tier=1,
    ),
    BudgetDocumentSpec(
        doc_id="frbm_statements",
        title="Statements of Fiscal Policy under the FRBM Act, 2026-27",
        filename="frbm1.pdf",
        url="https://www.indiabudget.gov.in/doc/frbm1.pdf",
        doc_type="fiscal_policy",
        tier=1,
    ),
]


def get_documents_by_tier(max_tier: int = 1) -> list[BudgetDocumentSpec]:
    """Return official budget document specifications up to the requested tier."""
    return [doc for doc in TIER_1_DOCUMENTS if doc.tier <= max_tier]
