"""Citation extraction, context formatting, and lightweight grounding checks."""

from langchain_core.documents import Document
from pydantic import BaseModel


class SourceCitation(BaseModel):
    """Structured citation metadata returned to CLI and Web API consumers."""

    doc_id: str
    title: str
    filename: str
    page_number: int
    content_type: str
    score: float
    snippet: str
    source_url: str = ""


def format_context_for_llm(retrieved: list[tuple[Document, float]]) -> str:
    """Format retrieved chunks with explicit document titles and page numbers."""
    blocks: list[str] = []
    for idx, (doc, _score) in enumerate(retrieved, start=1):
        title = doc.metadata.get("title", "Official Budget Document")
        page = doc.metadata.get("page_number", "?")
        content_type = doc.metadata.get("content_type", "narrative")
        blocks.append(
            f"[Excerpt {idx} | {title} | Page {page} | Type: {content_type}]\n"
            f"{doc.page_content}"
        )
    return "\n\n---\n\n".join(blocks)


def extract_citations(retrieved: list[tuple[Document, float]]) -> list[SourceCitation]:
    """Deduplicate retrieved chunks by (doc_id, page_number) into clean citations."""
    seen: set[tuple[str, int]] = set()
    citations: list[SourceCitation] = []

    for doc, score in retrieved:
        doc_id = str(doc.metadata.get("doc_id", "unknown"))
        page_number = int(doc.metadata.get("page_number", 0))
        key = (doc_id, page_number)
        if key in seen:
            continue
        seen.add(key)

        snippet_raw = " ".join(doc.page_content.split())
        snippet = snippet_raw[:240] + ("..." if len(snippet_raw) > 240 else "")
        citations.append(
            SourceCitation(
                doc_id=doc_id,
                title=str(doc.metadata.get("title", doc_id)),
                filename=str(doc.metadata.get("filename", "")),
                page_number=page_number,
                content_type=str(doc.metadata.get("content_type", "narrative")),
                score=round(float(score), 4),
                snippet=snippet,
                source_url=str(doc.metadata.get("source_url", "")),
            )
        )

    return citations


def verify_answer_has_citations(answer: str, citations: list[SourceCitation]) -> bool:
    """Verify non-empty answer either cites a source or explicitly declines."""
    lowered = answer.lower()
    if "do not contain sufficient information" in lowered:
        return True
    if not citations:
        return False
    return "page" in lowered or "[" in answer
