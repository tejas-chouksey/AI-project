"""Hybrid retriever combining ChromaDB dense search and BM25 lexical search."""

import logging
import re
from typing import Any

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from app.retrieval.budget_router import analyze_budget_query
from app.vectorstore.chroma_store import BudgetVectorStore

logger = logging.getLogger(__name__)

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)?")


def _tokenize(text: str) -> list[str]:
    """Tokenize text cleanly while preserving budget codes like 2026-27 or 115BAC."""
    return [tok.lower() for tok in TOKEN_PATTERN.findall(text)]


class HybridBudgetRetriever:
    """Combines dense vector search (ChromaDB) with sparse BM25 via RRF."""

    def __init__(self, vector_store: BudgetVectorStore, chunks: list[Document] | None = None) -> None:
        self.vector_store = vector_store
        self._chunks: list[Document] = chunks or []
        self._bm25: BM25Okapi | None = None
        if self._chunks:
            self.build_bm25_index(self._chunks)

    def build_bm25_index(self, chunks: list[Document]) -> None:
        """Build or refresh the in-memory BM25 lexical index."""
        self._chunks = chunks
        if not chunks:
            self._bm25 = None
            return
        tokenized_corpus = [_tokenize(doc.page_content) for doc in chunks]
        self._bm25 = BM25Okapi(tokenized_corpus)
        logger.info("Built BM25 index over %d chunks.", len(chunks))

    def _bm25_search(
        self,
        query: str,
        top_n: int,
        doc_type: str | None = None,
    ) -> list[tuple[Document, float]]:
        """Run BM25 keyword search with optional doc_type filter."""
        if not self._bm25 or not self._chunks:
            return []

        tokens = _tokenize(query)
        if not tokens:
            return []

        scores = self._bm25.get_scores(tokens)
        scored_docs: list[tuple[Document, float]] = []
        for idx, score in enumerate(scores):
            if score <= 0:
                continue
            doc = self._chunks[idx]
            if doc_type and doc.metadata.get("doc_type") != doc_type:
                continue
            scored_docs.append((doc, float(score)))

        scored_docs.sort(key=lambda pair: pair[1], reverse=True)
        return scored_docs[:top_n]

    def retrieve(
        self,
        query: str,
        k: int = 5,
        doc_type: str | None = None,
        financial_year: str | None = None,
    ) -> list[tuple[Document, float]]:
        """Retrieve top-k chunks using Reciprocal Rank Fusion + budget domain boosting."""
        where_clauses: list[dict[str, Any]] = []
        if doc_type:
            where_clauses.append({"doc_type": doc_type})
        if financial_year:
            where_clauses.append({"financial_year": financial_year})

        where_filter: dict[str, Any] | None = None
        if len(where_clauses) == 1:
            where_filter = where_clauses[0]
        elif len(where_clauses) > 1:
            where_filter = {"$and": where_clauses}

        candidate_k = max(k * 3, 12)
        dense_results = self.vector_store.similarity_search_with_score(
            query=query,
            k=candidate_k,
            where=where_filter,
        )
        bm25_results = self._bm25_search(query=query, top_n=candidate_k, doc_type=doc_type)

        signals = analyze_budget_query(query)
        rrf_k = 60.0
        fused_scores: dict[str, float] = {}
        doc_by_id: dict[str, Document] = {}

        for rank, (doc, _score) in enumerate(dense_results, start=1):
            chunk_id = str(doc.metadata.get("chunk_id") or f"dense-{rank}")
            doc_by_id[chunk_id] = doc
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + (1.0 / (rrf_k + rank))

        for rank, (doc, _score) in enumerate(bm25_results, start=1):
            chunk_id = str(doc.metadata.get("chunk_id") or f"bm25-{rank}")
            if financial_year and doc.metadata.get("financial_year") != financial_year:
                continue
            doc_by_id[chunk_id] = doc
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + (1.0 / (rrf_k + rank))

        # Apply gentle domain-aware boost when no explicit doc_type filter is set.
        for chunk_id, doc in doc_by_id.items():
            boost = 1.0
            if not doc_type and doc.metadata.get("doc_type") in signals.preferred_doc_types:
                boost += 0.15
            if signals.prefer_tables and doc.metadata.get("content_type") == "table":
                boost += 0.10
            fused_scores[chunk_id] *= boost

        ranked = sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)
        return [(doc_by_id[chunk_id], score) for chunk_id, score in ranked[:k]]
