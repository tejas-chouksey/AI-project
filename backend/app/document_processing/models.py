"""Structured data models for extracted and cleaned budget documents."""

from pydantic import BaseModel, Field


class ExtractedTable(BaseModel):
    """A single extracted table converted into LLM-readable Markdown."""

    table_index: int
    row_count: int
    column_count: int
    markdown: str


class ExtractedPage(BaseModel):
    """Cleaned text, tables, and page-level metadata for one PDF page."""

    page_number: int
    text: str
    tables: list[ExtractedTable] = Field(default_factory=list)
    combined_content: str
    has_tables: bool = False


class ProcessedDocument(BaseModel):
    """Complete extracted output for one official budget PDF."""

    doc_id: str
    title: str
    filename: str
    source_url: str
    doc_type: str
    financial_year: str
    source_org: str
    total_pages: int
    pages_with_tables: int
    pages: list[ExtractedPage]
