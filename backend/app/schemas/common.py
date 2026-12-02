"""Health, settings, and error schemas."""

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Service and local Ollama readiness status."""

    status: str
    app_name: str
    database_ok: bool
    vector_store_ok: bool
    ollama_reachable: bool
    llm_model: str
    embed_model: str
    llm_model_available: bool
    embed_model_available: bool
    available_models: list[str] = Field(default_factory=list)


class AppSettingsResponse(BaseModel):
    """Public runtime configuration (safe fields only; no local paths)."""

    llm_model: str
    embed_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    temperature: float
    num_ctx: int
    max_upload_size_mb: int
    allowed_extensions: list[str]
    available_models: list[str] = Field(default_factory=list)


class AppSettingsUpdateRequest(BaseModel):
    """Mutable runtime settings update payload."""

    llm_model: str | None = Field(default=None, min_length=1, max_length=120)
    chunk_size: int | None = Field(default=None, ge=200, le=4000)
    chunk_overlap: int | None = Field(default=None, ge=0, le=1000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    temperature: float | None = Field(default=None, ge=0.0, le=1.0)
    num_ctx: int | None = Field(default=None, ge=1024, le=32768)


class ErrorResponse(BaseModel):
    """Standardized API error response."""

    detail: str
