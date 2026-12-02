"""Document summarization request and response schemas."""

from pydantic import BaseModel, Field


class SummarizeRequest(BaseModel):
    """Single or multi-document summarization request."""

    document_ids: list[str] = Field(..., min_length=1, max_length=20)
    focus: str | None = Field(default=None, max_length=500)
    force_refresh: bool = False


class DocumentSummaryItem(BaseModel):
    """Summary of an individual document."""

    document_id: str
    filename: str
    page_count: int
    summary: str


class SummarizeResponse(BaseModel):
    """Individual summaries and optional combined executive synthesis."""

    summaries: list[DocumentSummaryItem]
    overall_summary: str | None = None
    model_used: str
