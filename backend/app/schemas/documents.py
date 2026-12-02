"""Document management request and response schemas."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class DocumentResponse(BaseModel):
    """Public metadata for an uploaded/indexed document (never exposes local paths)."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    filename: str
    file_type: str
    file_size: int
    content_hash: str
    page_count: int
    chunk_count: int
    character_count: int
    status: str
    error_message: str | None = None
    chunk_size: int
    chunk_overlap: int
    has_summary: bool = False
    created_at: datetime
    updated_at: datetime


class DocumentListResponse(BaseModel):
    """List of documents with aggregate counts."""

    documents: list[DocumentResponse]
    total: int


class DocumentProcessRequest(BaseModel):
    """Parameters for processing or re-indexing an existing document."""

    chunk_size: int | None = Field(default=None, ge=200, le=4000)
    chunk_overlap: int | None = Field(default=None, ge=0, le=1000)


class DocumentDeleteResponse(BaseModel):
    """Confirmation of document and vector deletion."""

    id: str
    filename: str
    deleted_vectors: int
    message: str
