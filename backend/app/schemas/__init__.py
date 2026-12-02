"""Pydantic schemas for request validation and API responses."""

from backend.app.schemas.chat import (
    ChatHistoryResponse,
    ChatMessageItem,
    ChatRequest,
    ChatResponse,
    ChatSessionSummary,
    CompareDocumentsRequest,
    CompareDocumentsResponse,
)
from backend.app.schemas.common import (
    AppSettingsResponse,
    AppSettingsUpdateRequest,
    ErrorResponse,
    HealthResponse,
)
from backend.app.schemas.documents import (
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentProcessRequest,
    DocumentResponse,
)
from backend.app.schemas.search import SearchRequest, SearchResponse, SourcePassage
from backend.app.schemas.summary import (
    DocumentSummaryItem,
    SummarizeRequest,
    SummarizeResponse,
)

__all__ = [
    "AppSettingsResponse",
    "AppSettingsUpdateRequest",
    "ChatHistoryResponse",
    "ChatMessageItem",
    "ChatRequest",
    "ChatResponse",
    "ChatSessionSummary",
    "CompareDocumentsRequest",
    "CompareDocumentsResponse",
    "DocumentDeleteResponse",
    "DocumentListResponse",
    "DocumentProcessRequest",
    "DocumentResponse",
    "DocumentSummaryItem",
    "ErrorResponse",
    "HealthResponse",
    "SearchRequest",
    "SearchResponse",
    "SourcePassage",
    "SummarizeRequest",
    "SummarizeResponse",
]
