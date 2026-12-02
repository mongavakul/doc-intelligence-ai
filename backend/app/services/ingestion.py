"""Document upload, validation, extraction, chunking, embedding, and deletion."""

from datetime import UTC, datetime
from pathlib import Path
import uuid

from backend.app.core.config import Settings
from backend.app.core.security import (
    compute_sha256,
    sanitize_filename,
    validate_file_extension,
)
from backend.app.database.repository import DocumentRepository
from backend.app.database.session import DatabaseManager
from backend.app.models.entities import DocumentRecord
from backend.app.schemas.documents import DocumentDeleteResponse, DocumentResponse
from backend.app.services.chunker import build_document_chunks
from backend.app.services.embeddings import OllamaEmbeddingService
from backend.app.services.extractor import DocumentExtractor
from backend.app.services.runtime_config import RuntimeConfigManager
from backend.app.services.vector_store import ChromaVectorStore


class DocumentValidationError(ValueError):
    """Raised when an uploaded file fails type, size, or extraction validation."""


class DuplicateDocumentError(Exception):
    """Raised when an identical document (SHA-256 match) is already indexed."""

    def __init__(self, existing_id: str, existing_filename: str) -> None:
        self.existing_id = existing_id
        self.existing_filename = existing_filename
        super().__init__(
            f"Duplicate document detected. Matches existing document '{existing_filename}' (ID: {existing_id})."
        )


class DocumentNotFoundError(LookupError):
    """Raised when a requested document ID does not exist."""


class IngestionService:
    """Coordinates the full local document ingestion and cleanup lifecycle."""

    def __init__(
        self,
        settings: Settings,
        db: DatabaseManager,
        extractor: DocumentExtractor,
        embeddings: OllamaEmbeddingService,
        vector_store: ChromaVectorStore,
        runtime_config: RuntimeConfigManager,
    ) -> None:
        self.settings = settings
        self.db = db
        self.extractor = extractor
        self.embeddings = embeddings
        self.vector_store = vector_store
        self.runtime_config = runtime_config

    async def upload_document(
        self,
        filename: str,
        content: bytes,
        auto_process: bool = True,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> DocumentResponse:
        """Validate, deduplicate, persist, and optionally index an uploaded document."""
        if not filename:
            raise DocumentValidationError("Filename is required.")

        try:
            file_type = validate_file_extension(filename, self.settings.allowed_extensions_set)
        except ValueError as exc:
            raise DocumentValidationError(str(exc)) from exc

        file_size = len(content)
        if file_size == 0:
            raise DocumentValidationError("Uploaded file is empty.")
        if file_size > self.settings.max_upload_size_bytes:
            raise DocumentValidationError(
                f"File exceeds maximum allowed size of {self.settings.max_upload_size_mb} MB."
            )

        effective_chunk_size = chunk_size or self.runtime_config.current.chunk_size
        effective_overlap = (
            chunk_overlap
            if chunk_overlap is not None
            else self.runtime_config.current.chunk_overlap
        )
        if effective_overlap >= effective_chunk_size:
            raise DocumentValidationError(
                "chunk_overlap must be strictly less than chunk_size."
            )

        safe_name = sanitize_filename(filename)
        content_hash = compute_sha256(content)

        async with self.db.session() as session:
            repo = DocumentRepository(session)
            existing = await repo.get_by_hash(content_hash)
            if existing is not None:
                raise DuplicateDocumentError(existing.id, existing.filename)

        # Validate text extraction before persisting permanently
        try:
            extraction = self.extractor.extract_from_bytes(content, file_type)
        except ValueError as exc:
            raise DocumentValidationError(str(exc)) from exc

        doc_id = uuid.uuid4().hex
        stored_filename = f"{doc_id}_{safe_name}"
        upload_path = Path(self.settings.upload_dir) / stored_filename
        upload_path.parent.mkdir(parents=True, exist_ok=True)
        upload_path.write_bytes(content)

        now = datetime.now(UTC)
        record = DocumentRecord(
            id=doc_id,
            filename=safe_name,
            stored_filename=stored_filename,
            file_type=file_type,
            file_size=file_size,
            content_hash=content_hash,
            page_count=extraction.page_count,
            chunk_count=0,
            character_count=extraction.total_characters,
            status="uploaded",
            chunk_size=effective_chunk_size,
            chunk_overlap=effective_overlap,
            created_at=now,
            updated_at=now,
        )

        async with self.db.session() as session:
            repo = DocumentRepository(session)
            await repo.create(record)

        if auto_process:
            return await self.process_document(
                doc_id=doc_id,
                chunk_size=effective_chunk_size,
                chunk_overlap=effective_overlap,
            )

        return self.to_response(record)

    async def process_document(
        self,
        doc_id: str,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> DocumentResponse:
        """Extract, clean, chunk, embed, and index an existing document."""
        async with self.db.session() as session:
            repo = DocumentRepository(session)
            record = await repo.get_by_id(doc_id)
            if record is None:
                raise DocumentNotFoundError(f"Document '{doc_id}' not found.")

            effective_chunk_size = chunk_size or record.chunk_size
            effective_overlap = (
                chunk_overlap if chunk_overlap is not None else record.chunk_overlap
            )
            if effective_overlap >= effective_chunk_size:
                raise DocumentValidationError(
                    "chunk_overlap must be strictly less than chunk_size."
                )

            stored_path = Path(self.settings.upload_dir) / record.stored_filename
            if not stored_path.exists():
                record.status = "failed"
                record.error_message = "Source document file is missing from storage."
                raise DocumentValidationError("Source document file is missing from storage.")

            record.status = "processing"
            record.error_message = None
            record.chunk_size = effective_chunk_size
            record.chunk_overlap = effective_overlap
            filename = record.filename
            file_type = record.file_type
            upload_ts = record.created_at.isoformat()

        try:
            extraction = self.extractor.extract_from_file(stored_path, file_type)
            chunks = build_document_chunks(
                pages=extraction.pages,
                document_id=doc_id,
                filename=filename,
                upload_timestamp=upload_ts,
                chunk_size=effective_chunk_size,
                chunk_overlap=effective_overlap,
            )
            if not chunks:
                raise DocumentValidationError("Document produced zero indexable text chunks.")

            vectors = await self.embeddings.embed_texts([c.text for c in chunks])
            # Clear previous chunks if re-processing with new chunk parameters
            self.vector_store.delete_document(doc_id)
            self.vector_store.upsert_chunks(chunks, vectors)

            async with self.db.session() as session:
                repo = DocumentRepository(session)
                updated = await repo.get_by_id(doc_id)
                if updated is None:
                    raise DocumentNotFoundError(f"Document '{doc_id}' not found.")
                updated.page_count = extraction.page_count
                updated.character_count = extraction.total_characters
                updated.chunk_count = len(chunks)
                updated.status = "indexed"
                updated.error_message = None
                updated.summary = None
                updated.updated_at = datetime.now(UTC)
                return self.to_response(updated)

        except Exception as exc:
            async with self.db.session() as session:
                repo = DocumentRepository(session)
                failed = await repo.get_by_id(doc_id)
                if failed is not None:
                    failed.status = "failed"
                    failed.error_message = str(exc)
                    failed.updated_at = datetime.now(UTC)
            raise

    async def list_documents(self) -> list[DocumentResponse]:
        """Return all uploaded documents sorted newest first."""
        async with self.db.session() as session:
            repo = DocumentRepository(session)
            records = await repo.list_all()
            return [self.to_response(r) for r in records]

    async def get_document(self, doc_id: str) -> DocumentResponse:
        """Return metadata for a single document."""
        async with self.db.session() as session:
            repo = DocumentRepository(session)
            record = await repo.get_by_id(doc_id)
            if record is None:
                raise DocumentNotFoundError(f"Document '{doc_id}' not found.")
            return self.to_response(record)

    async def delete_document(self, doc_id: str) -> DocumentDeleteResponse:
        """Delete a document, its local file, and all associated ChromaDB vectors."""
        async with self.db.session() as session:
            repo = DocumentRepository(session)
            record = await repo.get_by_id(doc_id)
            if record is None:
                raise DocumentNotFoundError(f"Document '{doc_id}' not found.")

            filename = record.filename
            stored_path = Path(self.settings.upload_dir) / record.stored_filename
            deleted_vectors = self.vector_store.delete_document(doc_id)
            if stored_path.exists():
                stored_path.unlink()
            await repo.delete(record)

        return DocumentDeleteResponse(
            id=doc_id,
            filename=filename,
            deleted_vectors=deleted_vectors,
            message=f"Deleted '{filename}' and {deleted_vectors} associated vector chunks.",
        )

    @staticmethod
    def to_response(record: DocumentRecord) -> DocumentResponse:
        return DocumentResponse(
            id=record.id,
            filename=record.filename,
            file_type=record.file_type,
            file_size=record.file_size,
            content_hash=record.content_hash,
            page_count=record.page_count,
            chunk_count=record.chunk_count,
            character_count=record.character_count,
            status=record.status,
            error_message=record.error_message,
            chunk_size=record.chunk_size,
            chunk_overlap=record.chunk_overlap,
            has_summary=bool(record.summary),
            created_at=record.created_at,
            updated_at=record.updated_at,
        )
