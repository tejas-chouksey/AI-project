"""Unit tests for Phase 2 PDF cleaning, table Markdown conversion, and validation."""

from pathlib import Path

from app.document_processing.cleaner import clean_cell, clean_text, table_to_markdown
from app.ingestion.catalog import get_documents_by_tier
from app.ingestion.downloader import validate_pdf


def test_clean_text_preserves_financial_ranges_and_fixes_hyphenation() -> None:
    """Line-wrapped words should join while fiscal year ranges stay intact."""
    raw = "Capital expen-\nditure for 2026-\n27 is ₹12,20,000\u00a0crore.\r\n\r\n\r\nNext line."
    cleaned = clean_text(raw)

    assert "expenditure" in cleaned
    assert "2026-\n27" in cleaned
    assert "₹12,20,000 crore." in cleaned
    assert "\n\n\n" not in cleaned


def test_clean_cell_escapes_pipes_and_newlines() -> None:
    """Table cells should stay single-line and escape Markdown pipe characters."""
    assert clean_cell("A | B\nLine 2") == "A \\| B Line 2"
    assert clean_cell(None) == ""


def test_table_to_markdown_formats_valid_grid_and_drops_empty_cols() -> None:
    """Extracted table rows should become valid Markdown without empty columns."""
    rows = [
        ["Indicator", "", "2025-26 RE", "2026-27 BE"],
        ["Fiscal Deficit", None, "4.4%", "4.3%"],
        ["", "", "", ""],
    ]
    markdown = table_to_markdown(rows)

    expected = (
        "| Indicator | 2025-26 RE | 2026-27 BE |\n"
        "| --- | --- | --- |\n"
        "| Fiscal Deficit | 4.4% | 4.3% |"
    )
    assert markdown == expected


def test_validate_pdf_rejects_missing_empty_and_non_pdf(tmp_path: Path) -> None:
    """PDF validator should reject missing, 0-byte, and non-PDF files."""
    missing = validate_pdf(tmp_path / "missing.pdf")
    assert missing.is_valid is False

    empty_file = tmp_path / "empty.pdf"
    empty_file.write_bytes(b"")
    assert validate_pdf(empty_file).is_valid is False

    html_file = tmp_path / "fake.pdf"
    html_file.write_text("<html>Not a PDF</html>", encoding="utf-8")
    res = validate_pdf(html_file)
    assert res.is_valid is False
    assert "Invalid PDF header" in res.error


def test_tier_1_catalog_contains_four_core_documents() -> None:
    """Tier 1 catalog should include all 4 core Union Budget 2026-27 documents."""
    docs = get_documents_by_tier(max_tier=1)
    assert len(docs) == 4
    assert {doc.doc_id for doc in docs} == {
        "budget_speech",
        "finance_bill_memo",
        "budget_at_a_glance",
        "frbm_statements",
    }
