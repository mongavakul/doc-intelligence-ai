"""Application configuration validated with Pydantic Settings."""

from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_ALLOWED_LOCAL_HOSTS = frozenset(
    {"localhost", "127.0.0.1", "::1", "0.0.0.0", "ollama", "host.docker.internal"}
)


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "DocuIntelligence"
    app_env: str = "development"
    log_level: str = "INFO"

    api_host: str = "127.0.0.1"
    api_port: int = 8000

    # Local Ollama settings (no external AI APIs permitted)
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_llm_model: str = "qwen3.5:4b"
    ollama_embed_model: str = "nomic-embed-text"
    ollama_timeout_seconds: float = 120.0
    ollama_num_ctx: int = Field(default=4096, ge=1024, le=32768)
    ollama_temperature: float = Field(default=0.1, ge=0.0, le=1.0)

    # Modular persistence (SQLite default; PostgreSQL supported via DATABASE_URL)
    database_url: str = "sqlite+aiosqlite:///./storage/docuintelligence.db"
    chroma_persist_dir: str = "./storage/chroma"
    chroma_collection_name: str = "docuintelligence_chunks"
    upload_dir: str = "./storage/uploads"

    # Ingestion limits & defaults
    max_upload_size_mb: int = Field(default=25, ge=1, le=200)
    allowed_extensions: str = "pdf,docx,txt"
    default_chunk_size: int = Field(default=1000, ge=200, le=4000)
    default_chunk_overlap: int = Field(default=200, ge=0, le=1000)

    # Retrieval & RAG defaults
    default_top_k: int = Field(default=5, ge=1, le=20)
    max_top_k: int = Field(default=20, ge=1, le=50)
    max_chat_history_turns: int = Field(default=6, ge=0, le=20)

    @field_validator("ollama_base_url")
    @classmethod
    def validate_local_ollama_url(cls, value: str) -> str:
        """Enforce local-only Ollama endpoint to guarantee zero external AI calls."""
        parsed = urlparse(value.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("OLLAMA_BASE_URL must be a valid HTTP(S) URL.")
        if parsed.hostname.lower() not in _ALLOWED_LOCAL_HOSTS:
            raise ValueError(
                "External AI hosts are disallowed. OLLAMA_BASE_URL must target "
                "a local host (localhost, 127.0.0.1, ::1, ollama, or host.docker.internal)."
            )
        return value.rstrip("/")

    @property
    def allowed_extensions_set(self) -> set[str]:
        """Return normalized allowed lowercase extensions without leading dots."""
        return {
            ext.strip().lower().lstrip(".")
            for ext in self.allowed_extensions.split(",")
            if ext.strip()
        }

    @property
    def max_upload_size_bytes(self) -> int:
        """Return max upload file size in bytes."""
        return self.max_upload_size_mb * 1024 * 1024

    def ensure_storage_dirs(self) -> None:
        """Create local directories needed for uploads, SQLite, and ChromaDB."""
        Path(self.upload_dir).mkdir(parents=True, exist_ok=True)
        Path(self.chroma_persist_dir).mkdir(parents=True, exist_ok=True)
        if self.database_url.startswith("sqlite"):
            # Extract path portion after sqlite+aiosqlite:/// or sqlite:///
            raw_path = self.database_url.split("///", maxsplit=1)[-1]
            if raw_path and raw_path != ":memory:":
                Path(raw_path).parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    settings = Settings()
    settings.ensure_storage_dirs()
    return settings
