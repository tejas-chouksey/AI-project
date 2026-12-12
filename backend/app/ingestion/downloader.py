"""Download and validate official government PDF documents."""

import hashlib
import logging
from pathlib import Path

import httpx
from pydantic import BaseModel
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.ingestion.catalog import BudgetDocumentSpec

logger = logging.getLogger(__name__)

DEFAULT_HEADERS = {
    "User-Agent": "IndiaBudgetRAG/1.0 (Educational Research Client)",
    "Accept": "application/pdf,*/*",
}


class PdfValidationResult(BaseModel):
    """Result of validating a local PDF file."""

    is_valid: bool
    page_count: int = 0
    size_bytes: int = 0
    sha256: str = ""
    error: str = ""


class DownloadResult(BaseModel):
    """Outcome for downloading and validating a single BudgetDocumentSpec."""

    doc_id: str
    title: str
    local_path: Path
    source_url: str
    status: str  # "downloaded" | "cached" | "failed"
    validation: PdfValidationResult


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file in chunks."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_pdf(file_path: Path) -> PdfValidationResult:
    """Verify file existence, %PDF header, and pypdf structural readability."""
    if not file_path.exists():
        return PdfValidationResult(is_valid=False, error="File does not exist")

    size_bytes = file_path.stat().st_size
    if size_bytes == 0:
        return PdfValidationResult(is_valid=False, error="File is empty (0 bytes)")

    with file_path.open("rb") as handle:
        header = handle.read(5)
    if header != b"%PDF-":
        return PdfValidationResult(
            is_valid=False,
            size_bytes=size_bytes,
            error=f"Invalid PDF header: {header!r}",
        )

    try:
        reader = PdfReader(str(file_path))
        page_count = len(reader.pages)
        if page_count == 0:
            return PdfValidationResult(
                is_valid=False,
                size_bytes=size_bytes,
                error="PDF contains 0 pages",
            )
    except (PdfReadError, Exception) as exc:
        return PdfValidationResult(
            is_valid=False,
            size_bytes=size_bytes,
            error=f"PDF structural check failed: {exc}",
        )

    return PdfValidationResult(
        is_valid=True,
        page_count=page_count,
        size_bytes=size_bytes,
        sha256=compute_sha256(file_path),
    )


def _stream_download(url: str, destination: Path, timeout_seconds: float = 60.0) -> None:
    """Stream a remote PDF to a temporary file and atomically replace destination."""
    temp_path = destination.with_suffix(".pdf.tmp")
    try:
        with httpx.Client(
            headers=DEFAULT_HEADERS,
            follow_redirects=True,
            timeout=timeout_seconds,
        ) as client:
            with client.stream("GET", url) as response:
                response.raise_for_status()
                with temp_path.open("wb") as output_file:
                    for chunk in response.iter_bytes(chunk_size=65536):
                        output_file.write(chunk)
        temp_path.replace(destination)
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise


def download_document(
    spec: BudgetDocumentSpec,
    raw_dir: Path,
    force: bool = False,
) -> DownloadResult:
    """Download and validate a single official document, using fallback URLs if needed."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    destination = raw_dir / spec.filename

    if destination.exists() and not force:
        cached_validation = validate_pdf(destination)
        if cached_validation.is_valid:
            logger.info("Using valid cached PDF for %s (%d pages)", spec.doc_id, cached_validation.page_count)
            return DownloadResult(
                doc_id=spec.doc_id,
                title=spec.title,
                local_path=destination,
                source_url=spec.url,
                status="cached",
                validation=cached_validation,
            )
        logger.warning("Cached PDF for %s failed validation (%s); re-downloading.", spec.doc_id, cached_validation.error)

    candidate_urls = [spec.url, *spec.fallback_urls]
    last_error = "No URLs attempted"

    for candidate_url in candidate_urls:
        try:
            logger.info("Downloading %s from %s", spec.doc_id, candidate_url)
            _stream_download(candidate_url, destination)
            validation = validate_pdf(destination)
            if validation.is_valid:
                logger.info(
                    "Verified %s: %d pages, %d bytes",
                    spec.doc_id,
                    validation.page_count,
                    validation.size_bytes,
                )
                return DownloadResult(
                    doc_id=spec.doc_id,
                    title=spec.title,
                    local_path=destination,
                    source_url=candidate_url,
                    status="downloaded",
                    validation=validation,
                )
            last_error = validation.error
            logger.warning("Downloaded file from %s failed validation: %s", candidate_url, last_error)
            if destination.exists():
                destination.unlink()
        except Exception as exc:
            last_error = str(exc)
            logger.warning("Download attempt failed for %s (%s): %s", spec.doc_id, candidate_url, exc)

    return DownloadResult(
        doc_id=spec.doc_id,
        title=spec.title,
        local_path=destination,
        source_url=spec.url,
        status="failed",
        validation=PdfValidationResult(is_valid=False, error=last_error),
    )


def download_all_documents(
    specs: list[BudgetDocumentSpec],
    raw_dir: Path,
    force: bool = False,
) -> list[DownloadResult]:
    """Download and validate a list of official document specifications."""
    return [download_document(spec, raw_dir=raw_dir, force=force) for spec in specs]
