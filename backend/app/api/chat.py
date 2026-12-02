"""Grounded Q&A, chat session history, and multi-document comparison endpoints."""

from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.api.dependencies import ServiceContainer, get_container
from backend.app.schemas.chat import (
    ChatHistoryResponse,
    ChatRequest,
    ChatResponse,
    ChatSessionSummary,
    CompareDocumentsRequest,
    CompareDocumentsResponse,
)
from backend.app.services.ingestion import DocumentNotFoundError

router = APIRouter(prefix="/chat", tags=["Q&A and Comparison"])


@router.post("/ask", response_model=ChatResponse, summary="Ask a question grounded in documents")
async def ask_question(
    payload: ChatRequest,
    container: ServiceContainer = Depends(get_container),
) -> ChatResponse:
    """Answer a natural-language question using retrieved document chunks and local LLM."""
    try:
        return await container.rag.answer_question(
            question=payload.question,
            session_id=payload.session_id,
            document_ids=payload.document_ids,
            top_k=payload.top_k,
        )
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.post(
    "/compare",
    response_model=CompareDocumentsResponse,
    summary="Compare two or more documents",
)
async def compare_documents(
    payload: CompareDocumentsRequest,
    container: ServiceContainer = Depends(get_container),
) -> CompareDocumentsResponse:
    """Compare selected documents on a chosen topic with inline page citations."""
    try:
        return await container.rag.compare_documents(
            document_ids=payload.document_ids,
            topic=payload.topic,
            top_k_per_doc=payload.top_k_per_doc,
        )
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.get(
    "/sessions",
    response_model=list[ChatSessionSummary],
    summary="List saved chat sessions",
)
async def list_sessions(
    container: ServiceContainer = Depends(get_container),
) -> list[ChatSessionSummary]:
    """List conversational Q&A sessions stored in the local database."""
    return await container.rag.list_chat_sessions()


@router.get(
    "/sessions/{session_id}",
    response_model=ChatHistoryResponse,
    summary="Get chat history for a session",
)
async def get_session_history(
    session_id: str,
    container: ServiceContainer = Depends(get_container),
) -> ChatHistoryResponse:
    """Return persisted turns and source passages for a chat session."""
    try:
        return await container.rag.get_chat_history(session_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.delete(
    "/sessions/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a chat session",
)
async def delete_session(
    session_id: str,
    container: ServiceContainer = Depends(get_container),
) -> None:
    """Delete a conversation session and its messages."""
    deleted = await container.rag.delete_chat_session(session_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chat session '{session_id}' not found.",
        )
