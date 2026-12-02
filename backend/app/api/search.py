"""Semantic search endpoint."""

from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.api.dependencies import ServiceContainer, get_container
from backend.app.schemas.search import SearchRequest, SearchResponse

router = APIRouter(prefix="/search", tags=["Search"])


@router.post("", response_model=SearchResponse, summary="Semantic search over documents")
async def search_documents(
    payload: SearchRequest,
    container: ServiceContainer = Depends(get_container),
) -> SearchResponse:
    """Embed the query locally and return the top matching document passages."""
    try:
        return await container.rag.search(
            query=payload.query,
            top_k=payload.top_k,
            document_ids=payload.document_ids,
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
