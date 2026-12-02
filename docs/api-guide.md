# REST API Guide

Interactive Swagger documentation is exposed at `http://127.0.0.1:8000/docs` and ReDoc at `http://127.0.0.1:8000/redoc`.

## Endpoints Summary

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Check SQLite, ChromaDB, Ollama, and model availability |
| `GET` | `/api/settings` | Fetch active runtime configuration |
| `PATCH` | `/api/settings` | Persist chunking, retrieval, and model overrides |
| `POST` | `/api/documents/upload` | Upload (`pdf`, `docx`, `txt`), deduplicate, and index |
| `GET` | `/api/documents` | List all uploaded documents |
| `GET` | `/api/documents/{doc_id}` | Get document metadata by ID |
| `POST` | `/api/documents/{doc_id}/process` | Process or re-index with custom chunk parameters |
| `DELETE` | `/api/documents/{doc_id}` | Delete document, local file, and ChromaDB vectors |
| `POST` | `/api/search` | Semantic vector search across all or selected documents |
| `POST` | `/api/chat/ask` | Grounded Q&A with citations and session follow-up history |
| `POST` | `/api/chat/compare` | Compare 2+ documents on a chosen topic |
| `GET` | `/api/chat/sessions` | List saved chat sessions |
| `GET` | `/api/chat/sessions/{session_id}` | Retrieve message history and source passages |
| `DELETE` | `/api/chat/sessions/{session_id}` | Delete a chat session |
| `POST` | `/api/summaries` | Summarize 1+ documents (plus overall synthesis for 2+) |

## Example `curl` Workflows

### Upload a PDF

```bash
curl -X POST http://127.0.0.1:8000/api/documents/upload \
  -F "file=@samples/northwind_cloud_sla.pdf" \
  -F "auto_process=true"
```

### Semantic Search

```bash
curl -X POST http://127.0.0.1:8000/api/search \
  -H "Content-Type: application/json" \
  -d '{"query": "disaster recovery RPO and RTO", "top_k": 3}'
```

### Ask a Grounded Question

```bash
curl -X POST http://127.0.0.1:8000/api/chat/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the monthly uptime commitment and P1 response time?"}'
```
