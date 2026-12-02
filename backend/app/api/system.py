"""Health check and runtime settings endpoints."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import text

from backend.app.api.dependencies import ServiceContainer, get_container
from backend.app.schemas.common import (
    AppSettingsResponse,
    AppSettingsUpdateRequest,
    HealthResponse,
)

router = APIRouter(tags=["System"])


def _model_matches(target: str, available: list[str]) -> bool:
    target_norm = target.lower()
    for name in available:
        lower_name = name.lower()
        if lower_name == target_norm or lower_name.split(":")[0] == target_norm:
            return True
    return False


@router.get("/health", response_model=HealthResponse, summary="Check local stack readiness")
async def health_check(
    container: ServiceContainer = Depends(get_container),
) -> HealthResponse:
    """Verify database, ChromaDB vector store, and local Ollama model availability."""
    db_ok = False
    try:
        async with container.db.session() as session:
            await session.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False

    vector_ok = False
    try:
        container.vector_store.count()
        vector_ok = True
    except Exception:
        vector_ok = False

    available_models = await container.llm.list_models()
    ollama_reachable = len(available_models) > 0 or await container.llm.is_reachable()

    llm_model = container.runtime_config.current.llm_model
    embed_model = container.runtime_config.current.embed_model

    return HealthResponse(
        status="ok" if (db_ok and vector_ok) else "degraded",
        app_name=container.settings.app_name,
        database_ok=db_ok,
        vector_store_ok=vector_ok,
        ollama_reachable=ollama_reachable,
        llm_model=llm_model,
        embed_model=embed_model,
        llm_model_available=_model_matches(llm_model, available_models),
        embed_model_available=_model_matches(embed_model, available_models),
        available_models=available_models,
    )


@router.get("/settings", response_model=AppSettingsResponse, summary="Get active settings")
async def get_app_settings(
    container: ServiceContainer = Depends(get_container),
) -> AppSettingsResponse:
    """Return safe runtime configuration and locally available Ollama models."""
    cfg = container.runtime_config.current
    available_models = await container.llm.list_models()
    return AppSettingsResponse(
        llm_model=cfg.llm_model,
        embed_model=cfg.embed_model,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
        top_k=cfg.top_k,
        temperature=cfg.temperature,
        num_ctx=cfg.num_ctx,
        max_upload_size_mb=container.settings.max_upload_size_mb,
        allowed_extensions=sorted(container.settings.allowed_extensions_set),
        available_models=available_models,
    )


@router.patch("/settings", response_model=AppSettingsResponse, summary="Update settings")
async def update_app_settings(
    payload: AppSettingsUpdateRequest,
    container: ServiceContainer = Depends(get_container),
) -> AppSettingsResponse:
    """Persist runtime overrides for chunking, retrieval, and local LLM parameters."""
    try:
        cfg = await container.runtime_config.update(payload)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    available_models = await container.llm.list_models()
    return AppSettingsResponse(
        llm_model=cfg.llm_model,
        embed_model=cfg.embed_model,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
        top_k=cfg.top_k,
        temperature=cfg.temperature,
        num_ctx=cfg.num_ctx,
        max_upload_size_mb=container.settings.max_upload_size_mb,
        allowed_extensions=sorted(container.settings.allowed_extensions_set),
        available_models=available_models,
    )
