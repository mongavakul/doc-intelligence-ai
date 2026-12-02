"""Single and multi-document summarization endpoints."""

from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.api.dependencies import ServiceContainer, get_container
from backend.app.schemas.summary import SummarizeRequest, SummarizeResponse
from backend.app.services.ingestion import DocumentNotFoundError

router = APIRouter(prefix="/summaries", tags=["Summaries"])


@router.post("", response_model=SummarizeResponse, summary="Summarize selected documents")
async def generate_summaries(
    payload: SummarizeRequest,
    container: ServiceContainer = Depends(get_container),
) -> SummarizeResponse:
    """Generate per-document summaries and an overall synthesis for multiple documents."""
    try:
        return await container.rag.summarize_documents(
            document_ids=payload.document_ids,
            focus=payload.focus,
            force_refresh=payload.force_refresh,
        )
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
