"""Application service container and FastAPI dependency providers."""

from dataclasses import dataclass

from fastapi import Request

from backend.app.core.config import Settings
from backend.app.database.session import DatabaseManager
from backend.app.services.embeddings import OllamaEmbeddingService
from backend.app.services.extractor import DocumentExtractor
from backend.app.services.ingestion import IngestionService
from backend.app.services.llm import OllamaLLMService
from backend.app.services.rag import RAGService
from backend.app.services.runtime_config import RuntimeConfigManager
from backend.app.services.vector_store import ChromaVectorStore


@dataclass
class ServiceContainer:
    """Holds initialized singleton services for the running FastAPI app."""

    settings: Settings
    db: DatabaseManager
    extractor: DocumentExtractor
    embeddings: OllamaEmbeddingService
    vector_store: ChromaVectorStore
    llm: OllamaLLMService
    runtime_config: RuntimeConfigManager
    ingestion: IngestionService
    rag: RAGService


def build_container(
    settings: Settings,
    embeddings: OllamaEmbeddingService | None = None,
    llm: OllamaLLMService | None = None,
) -> ServiceContainer:
    """Construct the service dependency graph."""
    settings.ensure_storage_dirs()
    db = DatabaseManager(settings.database_url)
    extractor = DocumentExtractor()
    embed_svc = embeddings or OllamaEmbeddingService(
        base_url=settings.ollama_base_url,
        model=settings.ollama_embed_model,
        timeout_seconds=settings.ollama_timeout_seconds,
    )
    llm_svc = llm or OllamaLLMService(
        base_url=settings.ollama_base_url,
        model=settings.ollama_llm_model,
        timeout_seconds=settings.ollama_timeout_seconds,
        num_ctx=settings.ollama_num_ctx,
        temperature=settings.ollama_temperature,
    )
    vector_store = ChromaVectorStore(
        persist_dir=settings.chroma_persist_dir,
        collection_name=settings.chroma_collection_name,
    )
    runtime_config = RuntimeConfigManager(settings=settings, db=db)
    ingestion = IngestionService(
        settings=settings,
        db=db,
        extractor=extractor,
        embeddings=embed_svc,
        vector_store=vector_store,
        runtime_config=runtime_config,
    )
    rag = RAGService(
        settings=settings,
        db=db,
        embeddings=embed_svc,
        vector_store=vector_store,
        llm=llm_svc,
        runtime_config=runtime_config,
    )
    return ServiceContainer(
        settings=settings,
        db=db,
        extractor=extractor,
        embeddings=embed_svc,
        vector_store=vector_store,
        llm=llm_svc,
        runtime_config=runtime_config,
        ingestion=ingestion,
        rag=rag,
    )


def get_container(request: Request) -> ServiceContainer:
    """FastAPI dependency returning the app's ServiceContainer."""
    return request.app.state.container
