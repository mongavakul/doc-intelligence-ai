"""FastAPI application entrypoint for DocuIntelligence."""

from contextlib import asynccontextmanager
import logging
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.chat import router as chat_router
from backend.app.api.dependencies import ServiceContainer, build_container
from backend.app.api.documents import router as documents_router
from backend.app.api.search import router as search_router
from backend.app.api.summaries import router as summaries_router
from backend.app.api.system import router as system_router
from backend.app.core.config import Settings, get_settings
from backend.app.core.logging import configure_logging

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    container: ServiceContainer | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level)

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        active_container = container or build_container(resolved_settings)
        await active_container.db.init_models()
        await active_container.runtime_config.load_overrides()
        fastapi_app.state.container = active_container
        logger.info(
            "DocuIntelligence started (LLM=%s, Embed=%s)",
            active_container.runtime_config.current.llm_model,
            active_container.runtime_config.current.embed_model,
        )
        yield
        await active_container.db.dispose()
        logger.info("DocuIntelligence shutdown complete.")

    app = FastAPI(
        title="DocuIntelligence API",
        description=(
            "Private, 100% local AI Document Intelligence Assistant powered by "
            "Ollama, ChromaDB, FastAPI, and PyMuPDF."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:8501",
            "http://127.0.0.1:8501",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server exception: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "An internal processing error occurred."},
        )

    app.include_router(system_router, prefix="/api")
    app.include_router(documents_router, prefix="/api")
    app.include_router(search_router, prefix="/api")
    app.include_router(chat_router, prefix="/api")
    app.include_router(summaries_router, prefix="/api")

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    cfg = get_settings()
    uvicorn.run(
        "backend.main:app",
        host=cfg.api_host,
        port=cfg.api_port,
        reload=False,
    )
