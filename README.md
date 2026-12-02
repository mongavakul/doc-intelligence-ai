# DocuIntelligence — Private AI Document Assistant

DocuIntelligence is a 100% local, open-source Retrieval-Augmented Generation (RAG) application for uploading documents, running semantic search, and asking natural-language questions with verifiable page-level citations—without paid APIs, cloud LLMs, or external telemetry.

Designed and tuned for **Apple Silicon (M-series) MacBooks with 16 GB RAM**.

---

## Features

- **Document Management**: Upload PDF, DOCX, and TXT files with extension/size validation, safe filename sanitization, SHA-256 deduplication, metadata tracking, re-indexing, and cascade deletion (removing files, SQLite rows, and ChromaDB vectors together).
- **Complete Ingestion Pipeline**: Page-preserving text extraction (`PyMuPDF`, `python-docx`), whitespace/control-char cleaning, configurable overlapping chunking, local embedding (`nomic-embed-text`), and persistent ChromaDB storage.
- **Semantic Search**: Embeds user queries locally and returns top-*K* ranked passages with similarity scores, filenames, and page numbers.
- **Grounded AI Q&A**: Uses local **Ollama (`qwen3.5:4b`)** with strict context-only prompting, `[filename, p. X]` citations, explicit "not found" fallback when evidence is missing, prompt-injection tag neutralization, and per-session conversational memory.
- **Multi-Document Intelligence**: Filter queries to specific documents, compare two or more documents side-by-side, generate per-document summaries, and synthesize an overall executive summary across selected files.
- **Modern Streamlit UI**: Dashboard, Upload page, Document Library, AI Chat with live Source References Panel, Summaries & Comparison, and persisted Application Settings.
- **Modular Persistence**: SQLite (WAL mode) by default via async SQLAlchemy repositories, easily configurable for PostgreSQL via `DATABASE_URL`.

---

## Architecture

```mermaid
flowchart TB
    U[User in Browser] --> FE[Streamlit Frontend :8501]
    FE -->|HTTP JSON| BE[FastAPI Backend :8000]

    subgraph Core Pipeline
        BE --> ING[Ingestion & Validation]
        ING --> EXT[PyMuPDF / python-docx / TXT]
        EXT --> CHK[Cleaner & Overlapping Chunker]
        CHK --> EMB[Ollama Embeddings: nomic-embed-text]
        EMB --> VEC[(ChromaDB Persistent Store)]
        ING --> SQL[(SQLite / PostgreSQL via SQLAlchemy)]
    end

    subgraph RAG & Intelligence
        BE --> RAG[RAG / Compare / Summarize Service]
        RAG --> EMB
        RAG --> VEC
        RAG --> SQL
        RAG --> LLM[Ollama Local LLM: qwen3.5:4b]
    end
```

See [docs/architecture.md](docs/architecture.md) for detailed component notes.

---

## Technology Stack

| Layer | Technology |
| :--- | :--- |
| **Language** | Python 3.12+ (tested on Python 3.14.3) |
| **Local LLM** | Ollama + `qwen3.5:4b` |
| **Local Embeddings** | Ollama + `nomic-embed-text` |
| **Backend API** | FastAPI + Uvicorn + Pydantic v2 |
| **Vector Store** | ChromaDB (`PersistentClient`, cosine similarity) |
| **Relational DB** | SQLAlchemy 2.0 Async + SQLite (`aiosqlite`) |
| **Document Parsing** | PyMuPDF (`pymupdf`), `python-docx` |
| **Frontend** | Streamlit |
| **Testing** | Pytest + `pytest-asyncio` + FastAPI `TestClient` |
| **Containerization** | Docker & Docker Compose |

---

## Prerequisites

- macOS (Apple Silicon M1/M2/M3/M4, 16 GB RAM)
- Python 3.12+
- Homebrew (`brew`)
- ~6 GB free disk space for local models and Python packages

---

## MacBook Installation & Setup

### 1. Install Ollama & Download Models

```bash
brew install ollama
```

Start the local Ollama server with Apple Silicon memory optimizations:

```bash
OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve
```

In a new terminal, pull the embedding and LLM models:

```bash
ollama pull nomic-embed-text
ollama pull qwen3.5:4b
```

Verify installed models:

```bash
ollama list
```

### 2. Python Environment Setup

```bash
git clone <your-repo-url>
cd doc-intelligence-ai
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

---

## Running the Application

### Option A: One-command Mac launcher

```bash
./scripts/start_mac.sh
```

### Option B: Run Backend and Frontend separately

**Run FastAPI Backend:**

```bash
source .venv/bin/activate
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

**Run Streamlit Frontend (new terminal):**

```bash
source .venv/bin/activate
streamlit run frontend/app.py --server.port 8501 --server.address 127.0.0.1
```

Open:
- **Streamlit App:** http://127.0.0.1:8501
- **Swagger API Docs:** http://127.0.0.1:8000/docs

### Option C: Docker Compose (Optional)

```bash
docker compose up --build -d
docker exec -it docuintelligence-ollama ollama pull nomic-embed-text
docker exec -it docuintelligence-ollama ollama pull qwen3.5:4b
```

---

## API Documentation

Full endpoint reference and `curl` examples are in [docs/api-guide.md](docs/api-guide.md) and interactively at `/docs`.

Core endpoints:
- `GET /api/health` — Database, ChromaDB, Ollama, and model readiness
- `POST /api/documents/upload` — Upload & index PDF, DOCX, TXT
- `GET /api/documents` / `GET /api/documents/{id}` — List and inspect documents
- `POST /api/documents/{id}/process` — Re-index with custom chunk size/overlap
- `DELETE /api/documents/{id}` — Delete document, local file, and ChromaDB vectors
- `POST /api/search` — Semantic search with configurable `top_k` and document filters
- `POST /api/chat/ask` — Grounded conversational Q&A with citations
- `POST /api/chat/compare` — Compare multiple documents on a chosen topic
- `POST /api/summaries` — Single and multi-document summarization
- `GET` / `PATCH /api/settings` — Runtime configuration persistence

---

## Example Questions (Try with `samples/`)

Synthetic demo files are included in `samples/` (`northwind_cloud_sla.pdf`, `meridian_security_policy.docx`, `vendor_comparison_notes.txt`):

1. *"What is Northwind Cloud's monthly uptime commitment and P1 response time?"*
2. *"What are the RPO and RTO targets for disaster recovery?"*
3. *"What is the annual home-office equipment stipend in the Meridian policy?"*
4. *"Compare Northwind Cloud and Alpine Compute on pricing, SLA, and disaster recovery."*
5. *"What is the CEO's personal phone number?"* *(Verifies grounded refusal when information is absent.)*

---

## Automated Testing

Run unit and API tests (uses mocked Ollama so no model download is required):

```bash
.venv/bin/pytest -v -m "not integration"
```

Run live integration tests against local Ollama (`nomic-embed-text` + `qwen3.5:4b`):

```bash
RUN_OLLAMA_INTEGRATION=1 .venv/bin/pytest -v -m integration
```

---

## Screenshots

Add screenshots of the running Streamlit UI here before publishing demos:

- `docs/screenshots/dashboard.png` — Dashboard & local stack readiness
- `docs/screenshots/chat_sources.png` — AI Chat with Source References Panel
- `docs/screenshots/compare_summaries.png` — Multi-document comparison & summaries

---

## Limitations

- **Development / Local Prototype**: Designed for single-user local execution on a personal workstation. It does not include authentication, multi-tenant RBAC, TLS termination, rate limiting, or virus scanning required before production deployment.
- **No OCR for Scanned PDFs**: Image-only PDFs without an embedded text layer will be rejected with a clear validation message until an OCR pre-processor (e.g., Tesseract) is added.
- **Context Budget on 16 GB RAM**: Default `num_ctx=4096` keeps memory comfortable on 16 GB MacBooks; very large documents rely on top-*K* retrieval rather than stuffing entire books into one prompt.

## Future Enhancements

- OCR pipeline support (Tesseract / Apple Vision) for scanned PDFs
- Streaming token responses in the chat UI (`/api/chat/ask/stream`)
- Hybrid BM25 + dense vector reranking
- PostgreSQL + `pgvector` deployment profile with authentication

---

## License

Licensed under the [MIT License](LICENSE). Verify third-party model licenses (`qwen3.5:4b`, `nomic-embed-text`) for your intended distribution or commercial use case.
