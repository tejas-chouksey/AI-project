"""Local Hugging Face embedding wrapper for CPU/GPU inference."""

from functools import lru_cache
import logging

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

from app.config.settings import Settings

logger = logging.getLogger(__name__)

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class LocalBudgetEmbeddings(Embeddings):
    """Embeddings wrapper that applies BGE query instruction prefixes when needed."""

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device
        self._apply_bge_prefix = "bge-" in model_name.lower()
        logger.info("Loading local embedding model %s on %s", model_name, device)
        self._inner = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": device},
            encode_kwargs={"normalize_embeddings": True},
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks without query instruction prefix."""
        return self._inner.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        """Embed a user query, adding the BGE retrieval instruction if applicable."""
        query_text = f"{BGE_QUERY_PREFIX}{text}" if self._apply_bge_prefix else text
        return self._inner.embed_query(query_text)


@lru_cache(maxsize=2)
def get_embedding_model(model_name: str, device: str = "cpu") -> LocalBudgetEmbeddings:
    """Return a cached LocalBudgetEmbeddings instance."""
    return LocalBudgetEmbeddings(model_name=model_name, device=device)


def create_embeddings(settings: Settings) -> LocalBudgetEmbeddings:
    """Create or retrieve the configured local embedding model."""
    return get_embedding_model(
        model_name=settings.embedding_model,
        device=settings.embedding_device,
    )
