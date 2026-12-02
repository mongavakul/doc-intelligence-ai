"""Conversational Q&A and document comparison schemas."""

from datetime import datetime

from pydantic import BaseModel, Field

from backend.app.schemas.search import SourcePassage


class ChatRequest(BaseModel):
    """RAG question answering request."""

    question: str = Field(..., min_length=1, max_length=4000)
    session_id: str | None = Field(default=None, max_length=64)
    document_ids: list[str] | None = Field(default=None)
    top_k: int = Field(default=5, ge=1, le=20)


class ChatResponse(BaseModel):
    """Grounded AI answer with source citations."""

    session_id: str
    question: str
    answer: str
    sources: list[SourcePassage]
    citations: list[str]
    model_used: str
    insufficient_context: bool = False


class CompareDocumentsRequest(BaseModel):
    """Request to compare two or more documents on a specific focus or overall."""

    document_ids: list[str] = Field(..., min_length=2, max_length=10)
    topic: str = Field(
        default="key themes, agreements, differences, and unique details",
        min_length=2,
        max_length=1000,
    )
    top_k_per_doc: int = Field(default=4, ge=1, le=10)


class CompareDocumentsResponse(BaseModel):
    """Structured multi-document comparison answer with source citations."""

    document_ids: list[str]
    document_names: list[str]
    topic: str
    comparison: str
    sources: list[SourcePassage]
    model_used: str


class ChatMessageItem(BaseModel):
    """Single message in a chat session."""

    id: int
    role: str
    content: str
    sources: list[SourcePassage] = Field(default_factory=list)
    created_at: datetime


class ChatHistoryResponse(BaseModel):
    """Full message history for a session."""

    session_id: str
    title: str
    messages: list[ChatMessageItem]


class ChatSessionSummary(BaseModel):
    """Metadata summary for a chat session."""

    id: str
    title: str
    created_at: datetime
    updated_at: datetime
