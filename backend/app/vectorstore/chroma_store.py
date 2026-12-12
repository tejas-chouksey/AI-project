"""Persistent local ChromaDB vector store management."""

import logging
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.config.settings import Settings

logger = logging.getLogger(__name__)


class BudgetVectorStore:
    """Wrapper around local persistent ChromaDB for Union Budget chunks."""

    def __init__(self, settings: Settings, embeddings: Embeddings) -> None:
        self.settings = settings
        self.embeddings = embeddings
        self.settings.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
        self.store = Chroma(
            collection_name=self.settings.chroma_collection_name,
            embedding_function=self.embeddings,
            persist_directory=str(self.settings.chroma_persist_dir),
        )

    def count(self) -> int:
        """Return total number of indexed vectors in the collection."""
        return self.store._collection.count()

    def index_chunks(
        self,
        chunks: list[Document],
        batch_size: int = 100,
        reset: bool = False,
    ) -> int:
        """Upsert document chunks into ChromaDB using deterministic chunk IDs."""
        if reset:
            logger.info("Resetting ChromaDB collection %s", self.settings.chroma_collection_name)
            self.store.reset_collection()

        if not chunks:
            return 0

        total_indexed = 0
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            ids = [str(doc.metadata["chunk_id"]) for doc in batch]
            self.store.add_documents(documents=batch, ids=ids)
            total_indexed += len(batch)

        logger.info("Indexed %d chunks into ChromaDB.", total_indexed)
        return total_indexed

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[tuple[Document, float]]:
        """Run dense similarity search with optional Chroma metadata filters."""
        return self.store.similarity_search_with_relevance_scores(
            query=query,
            k=k,
            filter=where,
        )
