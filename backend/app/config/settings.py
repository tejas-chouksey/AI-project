"""Centralized application settings loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
ENV_FILE_PATH = BACKEND_DIR / ".env"


class Settings(BaseSettings):
    """Typed configuration for the Union Budget RAG backend."""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE_PATH,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_name: str = "Indian Union Budget 2026-27 RAG"
    app_env: Literal["development", "testing", "production"] = "development"
    log_level: str = "INFO"

    # LLM configuration (100% free providers supported by default)
    llm_provider: Literal["ollama", "groq", "google_genai"] = "ollama"
    llm_model: str = "llama3.2:3b"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    ollama_base_url: str = "http://localhost:11434"
    groq_api_key: str = ""
    google_api_key: str = ""

    # Local embeddings
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_device: str = "cpu"

    # Storage paths
    chroma_collection_name: str = "union_budget_2026_27"
    backend_dir: Path = BACKEND_DIR

    @property
    def raw_data_dir(self) -> Path:
        """Directory for downloaded official PDF documents."""
        return self.backend_dir / "data" / "raw"

    @property
    def processed_data_dir(self) -> Path:
        """Directory for cleaned extracted document JSON files."""
        return self.backend_dir / "data" / "processed"

    @property
    def chroma_persist_dir(self) -> Path:
        """Directory for local persistent ChromaDB storage."""
        return self.backend_dir / "chroma_db"

    @property
    def log_dir(self) -> Path:
        """Directory for application log files."""
        return self.backend_dir / "logs"

    def ensure_directories(self) -> None:
        """Create required local storage directories if missing."""
        for directory in (
            self.raw_data_dir,
            self.processed_data_dir,
            self.chroma_persist_dir,
            self.log_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    settings = Settings()
    settings.ensure_directories()
    return settings
