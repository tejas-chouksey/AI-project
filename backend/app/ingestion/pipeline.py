"""Coordinator for Phase 2 document downloading, validation, and extraction."""

import logging

from pydantic import BaseModel

from app.config.settings import Settings
from app.document_processing.pdf_extractor import (
    process_pdf_document,
    save_processed_document,
)
from app.ingestion.catalog import get_documents_by_tier
from app.ingestion.downloader import DownloadResult, download_document

logger = logging.getLogger(__name__)


class DocumentIngestionRecord(BaseModel):
    """Summary of download, validation, and extraction for one document."""

    doc_id: str
    title: str
    download_status: str
    page_count: int = 0
    pages_with_tables: int = 0
    size_bytes: int = 0
    processed_path: str = ""
    error: str = ""


class IngestionSummary(BaseModel):
    """Aggregate report returned by the Phase 2 ingestion pipeline."""

    total_requested: int
    succeeded: int
    failed: int
    records: list[DocumentIngestionRecord]


def run_ingestion_pipeline(
    settings: Settings,
    max_tier: int = 1,
    force_download: bool = False,
) -> IngestionSummary:
    """Download, validate, extract, and persist official Union Budget PDFs."""
    specs = get_documents_by_tier(max_tier=max_tier)
    records: list[DocumentIngestionRecord] = []

    for spec in specs:
        download_res: DownloadResult = download_document(
            spec=spec,
            raw_dir=settings.raw_data_dir,
            force=force_download,
        )
        if not download_res.validation.is_valid:
            records.append(
                DocumentIngestionRecord(
                    doc_id=spec.doc_id,
                    title=spec.title,
                    download_status=download_res.status,
                    error=download_res.validation.error,
                )
            )
            continue

        try:
            processed_doc = process_pdf_document(spec=spec, pdf_path=download_res.local_path)
            output_path = save_processed_document(
                document=processed_doc,
                processed_dir=settings.processed_data_dir,
            )
            records.append(
                DocumentIngestionRecord(
                    doc_id=spec.doc_id,
                    title=spec.title,
                    download_status=download_res.status,
                    page_count=processed_doc.total_pages,
                    pages_with_tables=processed_doc.pages_with_tables,
                    size_bytes=download_res.validation.size_bytes,
                    processed_path=str(output_path),
                )
            )
        except Exception as exc:
            logger.exception("Extraction failed for %s", spec.doc_id)
            records.append(
                DocumentIngestionRecord(
                    doc_id=spec.doc_id,
                    title=spec.title,
                    download_status=download_res.status,
                    page_count=download_res.validation.page_count,
                    size_bytes=download_res.validation.size_bytes,
                    error=f"Extraction failed: {exc}",
                )
            )

    succeeded = sum(1 for record in records if not record.error)
    failed = len(records) - succeeded
    return IngestionSummary(
        total_requested=len(specs),
        succeeded=succeeded,
        failed=failed,
        records=records,
    )
