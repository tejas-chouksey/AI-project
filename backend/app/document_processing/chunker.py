"""Table-aware document chunking with metadata preservation."""

import json
import logging
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.document_processing.models import ProcessedDocument

logger = logging.getLogger(__name__)


def load_processed_documents(processed_dir: Path) -> list[ProcessedDocument]:
    """Load all processed document JSON files from disk."""
    if not processed_dir.exists():
        return []

    documents: list[ProcessedDocument] = []
    for json_path in sorted(processed_dir.glob("*.json")):
        raw_json = json_path.read_text(encoding="utf-8")
        documents.append(ProcessedDocument.model_validate_json(raw_json))
    return documents


def _split_large_markdown_table(markdown: str, max_chars: int) -> list[str]:
    """Split an oversized Markdown table by rows while repeating the table header."""
    if len(markdown) <= max_chars:
        return [markdown]

    lines = markdown.splitlines()
    if len(lines) < 3:
        return [markdown]

    header_block = "\n".join(lines[:2])
    body_rows = lines[2:]
    parts: list[str] = []
    current_rows: list[str] = []
    current_len = len(header_block)

    for row in body_rows:
        row_len = len(row) + 1
        if current_rows and current_len + row_len > max_chars:
            parts.append(header_block + "\n" + "\n".join(current_rows))
            current_rows = [row]
            current_len = len(header_block) + row_len
        else:
            current_rows.append(row)
            current_len += row_len

    if current_rows:
        parts.append(header_block + "\n" + "\n".join(current_rows))

    return parts


def chunk_processed_document(
    document: ProcessedDocument,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    table_max_chars: int = 2500,
) -> list[Document]:
    """Convert a ProcessedDocument into metadata-rich narrative and table chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[Document] = []
    for page in document.pages:
        base_metadata = {
            "doc_id": document.doc_id,
            "title": document.title,
            "filename": document.filename,
            "source_url": document.source_url,
            "doc_type": document.doc_type,
            "financial_year": document.financial_year,
            "page_number": page.page_number,
        }

        if page.text.strip():
            prose_splits = splitter.split_text(page.text)
            for idx, text_chunk in enumerate(prose_splits, start=1):
                chunk_id = f"{document.doc_id}:p{page.page_number}:narrative:{idx}"
                chunks.append(
                    Document(
                        page_content=text_chunk,
                        metadata={
                            **base_metadata,
                            "content_type": "narrative",
                            "chunk_index": idx,
                            "chunk_id": chunk_id,
                        },
                    )
                )

        table_counter = 0
        for table in page.tables:
            table_parts = _split_large_markdown_table(table.markdown, max_chars=table_max_chars)
            for part in table_parts:
                table_counter += 1
                chunk_id = f"{document.doc_id}:p{page.page_number}:table:{table_counter}"
                chunks.append(
                    Document(
                        page_content=part,
                        metadata={
                            **base_metadata,
                            "content_type": "table",
                            "chunk_index": table_counter,
                            "chunk_id": chunk_id,
                        },
                    )
                )

    logger.info("Chunked %s into %d chunks.", document.doc_id, len(chunks))
    return chunks


def chunk_all_documents(
    processed_dir: Path,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[Document]:
    """Load and chunk all processed documents in processed_dir."""
    all_chunks: list[Document] = []
    for doc in load_processed_documents(processed_dir):
        all_chunks.extend(
            chunk_processed_document(
                doc,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return all_chunks
