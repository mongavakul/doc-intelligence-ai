"""Semantic search request and response schemas."""

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    """Semantic search query payload."""

    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    document_ids: list[str] | None = Field(default=None)


class SourcePassage(BaseModel):
    """Retrieved document chunk with score and citation metadata."""

    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str
    score: float = Field(..., ge=0.0, le=1.0)
    upload_timestamp: str | None = None


class SearchResponse(BaseModel):
    """Semantic search results payload."""

    query: str
    top_k: int
    results: list[SourcePassage]
    total_results: int
