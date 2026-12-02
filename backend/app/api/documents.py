"""Document upload, inspection, processing, and deletion endpoints."""

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    UploadFile,
    status,
)

from backend.app.api.dependencies import ServiceContainer, get_container
from backend.app.schemas.documents import (
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentProcessRequest,
    DocumentResponse,
)
from backend.app.services.ingestion import (
    DocumentNotFoundError,
    DocumentValidationError,
    DuplicateDocumentError,
)

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post(
    "/upload",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and optionally index a document",
)
async def upload_document(
    file: UploadFile = File(...),
    auto_process: bool = Form(default=True),
    chunk_size: int | None = Form(default=None, ge=200, le=4000),
    chunk_overlap: int | None = Form(default=None, ge=0, le=1000),
    container: ServiceContainer = Depends(get_container),
) -> DocumentResponse:
    """Upload a PDF, DOCX, or TXT file, validate it, and index it locally."""
    content = await file.read()
    try:
        return await container.ingestion.upload_document(
            filename=file.filename or "",
            content=content,
            auto_process=auto_process,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    except DuplicateDocumentError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except DocumentValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.get("", response_model=DocumentListResponse, summary="List uploaded documents")
async def list_documents(
    container: ServiceContainer = Depends(get_container),
) -> DocumentListResponse:
    """Return metadata for all uploaded documents."""
    docs = await container.ingestion.list_documents()
    return DocumentListResponse(documents=docs, total=len(docs))


@router.get("/{doc_id}", response_model=DocumentResponse, summary="Get document details")
async def get_document(
    doc_id: str,
    container: ServiceContainer = Depends(get_container),
) -> DocumentResponse:
    """Return metadata for a single document ID."""
    try:
        return await container.ingestion.get_document(doc_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post(
    "/{doc_id}/process",
    response_model=DocumentResponse,
    summary="Process or re-index a document",
)
async def process_document(
    doc_id: str,
    payload: DocumentProcessRequest | None = None,
    container: ServiceContainer = Depends(get_container),
) -> DocumentResponse:
    """Run extraction, chunking, embedding, and vector indexing for a document."""
    req = payload or DocumentProcessRequest()
    try:
        return await container.ingestion.process_document(
            doc_id=doc_id,
            chunk_size=req.chunk_size,
            chunk_overlap=req.chunk_overlap,
        )
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except DocumentValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.delete(
    "/{doc_id}",
    response_model=DocumentDeleteResponse,
    summary="Delete a document and its vectors",
)
async def delete_document(
    doc_id: str,
    container: ServiceContainer = Depends(get_container),
) -> DocumentDeleteResponse:
    """Delete a document record, local uploaded file, and ChromaDB vector chunks."""
    try:
        return await container.ingestion.delete_document(doc_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
