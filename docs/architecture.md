# Architecture Overview

DocuIntelligence uses a modular, local-first Retrieval-Augmented Generation (RAG) architecture designed for Apple Silicon Macs with 16 GB RAM.

## System Components

```mermaid
flowchart LR
    User[Browser User] --> UI[Streamlit Frontend :8501]
    UI -->|REST / JSON| API[FastAPI Backend :8000]

    subgraph Ingestion & Storage
        API --> ING[Ingestion Service]
        ING --> EXT[Extractor: PyMuPDF / python-docx / TXT]
        EXT --> CHK[Cleaner & Overlapping Chunker]
        CHK --> EMB[Ollama Embedder: nomic-embed-text]
        EMB --> VDB[(ChromaDB PersistentClient)]
        ING --> DB[(SQLite / SQLAlchemy Async)]
        ING --> FS[(storage/uploads)]
    end

    subgraph Retrieval & Reasoning
        API --> RAG[RAG Service]
        RAG --> EMB
        RAG --> VDB
        RAG --> DB
        RAG --> LLM[Ollama LLM: qwen3.5:4b]
    end
```

## Layer Responsibilities

1. **`backend/app/core/`**: Pydantic Settings validation (enforcing local-only `OLLAMA_BASE_URL`), logging, filename sanitization, SHA-256 hashing, and prompt-injection tag neutralization.
2. **`backend/app/models/` & `backend/app/database/`**: Async SQLAlchemy 2.0 ORM models and repository classes (`DocumentRepository`, `ChatRepository`, `ConfigRepository`). Uses SQLite with WAL mode by default; swapping `DATABASE_URL` enables PostgreSQL without modifying service code.
3. **`backend/app/services/`**:
   - `extractor.py`: Extracts text page-by-page from PDF, DOCX, and TXT while preserving page numbers.
   - `chunker.py`: Normalizes text and generates overlapping chunks with `document_id`, `filename`, `page_number`, `chunk_id`, and `upload_timestamp`.
   - `embeddings.py`: Batches chunk embedding requests to local Ollama `/api/embed`.
   - `vector_store.py`: Manages persistent cosine-similarity vector indexing and deletion in ChromaDB (`anonymized_telemetry=False`).
   - `llm.py`: Calls local Ollama `/api/chat` with `num_ctx=4096` and `temperature=0.1` tuned for 16 GB unified memory.
   - `ingestion.py` & `rag.py`: Coordinate deduplication, indexing, cascade deletion, grounded Q&A, multi-document comparison, and summarization.
4. **`backend/app/api/`**: Clean FastAPI routers with Pydantic request/response DTOs and Swagger OpenAPI documentation at `/docs`.
5. **`frontend/`**: Modular Streamlit UI (`app.py` + `components/`) communicating exclusively with FastAPI via `frontend/api_client.py`.

## Apple Silicon Memory Optimization

- Default LLM is **`qwen3.5:4b`** (~4 GB footprint) with `num_ctx=4096` and `think=False` for fast local inference.
- `scripts/start_mac.sh` enables `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0` to keep KV cache RAM overhead low on 16 GB M-series MacBooks.
- Embeddings are generated in small batches (`batch_size=16`) using `nomic-embed-text` (~274 MB).
