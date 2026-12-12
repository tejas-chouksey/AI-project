"""Page-aware PDF text and financial table extractor using pdfplumber."""

import json
import logging
from pathlib import Path
from typing import Any

import pdfplumber

from app.document_processing.cleaner import clean_text, table_to_markdown
from app.document_processing.models import ExtractedPage, ExtractedTable, ProcessedDocument
from app.ingestion.catalog import BudgetDocumentSpec

logger = logging.getLogger(__name__)


def _is_inside_bboxes(obj: dict[str, Any], bboxes: list[tuple[float, float, float, float]]) -> bool:
    """Return True if a pdfplumber character/word object lies inside any table bounding box."""
    x0 = float(obj.get("x0", 0.0))
    top = float(obj.get("top", 0.0))
    x1 = float(obj.get("x1", 0.0))
    bottom = float(obj.get("bottom", 0.0))
    cx = (x0 + x1) / 2.0
    cy = (top + bottom) / 2.0

    for bx0, btop, bx1, bbottom in bboxes:
        if bx0 <= cx <= bx1 and btop <= cy <= bbottom:
            return True
    return False


def _extract_tables_from_page(page: pdfplumber.page.Page) -> tuple[list[ExtractedTable], list[tuple[float, float, float, float]]]:
    """Extract tables as Markdown and return their bounding boxes."""
    found_tables = page.find_tables()
    extracted: list[ExtractedTable] = []
    bboxes: list[tuple[float, float, float, float]] = []

    for idx, table_obj in enumerate(found_tables, start=1):
        raw_rows = table_obj.extract()
        if not raw_rows:
            continue
        markdown = table_to_markdown(raw_rows)
        if not markdown:
            continue

        lines = markdown.splitlines()
        col_count = lines[0].count("|") - 1
        row_count = max(0, len(lines) - 2)  # Exclude header and separator rows.
        extracted.append(
            ExtractedTable(
                table_index=idx,
                row_count=row_count,
                column_count=col_count,
                markdown=markdown,
            )
        )
        bboxes.append(tuple(float(v) for v in table_obj.bbox))

    return extracted, bboxes


def extract_page_content(page: pdfplumber.page.Page, page_number: int) -> ExtractedPage:
    """Extract cleaned narrative text and Markdown tables for a single page."""
    tables, table_bboxes = _extract_tables_from_page(page)

    if table_bboxes:
        narrative_page = page.filter(lambda obj: not _is_inside_bboxes(obj, table_bboxes))
        raw_narrative = narrative_page.extract_text() or ""
    else:
        raw_narrative = page.extract_text() or ""

    cleaned_narrative = clean_text(raw_narrative)
    sections: list[str] = []
    if cleaned_narrative:
        sections.append(cleaned_narrative)

    for table in tables:
        sections.append(f"[Table {table.table_index}]\n{table.markdown}")

    combined_content = "\n\n".join(sections).strip()
    return ExtractedPage(
        page_number=page_number,
        text=cleaned_narrative,
        tables=tables,
        combined_content=combined_content,
        has_tables=bool(tables),
    )


def process_pdf_document(spec: BudgetDocumentSpec, pdf_path: Path) -> ProcessedDocument:
    """Extract all pages from a local PDF into a structured ProcessedDocument."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at {pdf_path}")

    pages: list[ExtractedPage] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page_idx, page in enumerate(pdf.pages, start=1):
            extracted_page = extract_page_content(page, page_number=page_idx)
            pages.append(extracted_page)

    pages_with_tables = sum(1 for page in pages if page.has_tables)
    logger.info(
        "Extracted %s: %d pages (%d pages with tables)",
        spec.doc_id,
        len(pages),
        pages_with_tables,
    )

    return ProcessedDocument(
        doc_id=spec.doc_id,
        title=spec.title,
        filename=spec.filename,
        source_url=spec.url,
        doc_type=spec.doc_type,
        financial_year=spec.financial_year,
        source_org=spec.source_org,
        total_pages=len(pages),
        pages_with_tables=pages_with_tables,
        pages=pages,
    )


def save_processed_document(document: ProcessedDocument, processed_dir: Path) -> Path:
    """Persist a ProcessedDocument as readable UTF-8 JSON."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_path = processed_dir / f"{document.doc_id}.json"
    output_path.write_text(document.model_dump_json(indent=2), encoding="utf-8")
    logger.info("Saved processed document JSON to %s", output_path)
    return output_path
