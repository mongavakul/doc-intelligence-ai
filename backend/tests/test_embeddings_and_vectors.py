"""Tests for OllamaEmbeddingService (HTTP mocked) and persistent ChromaVectorStore."""

import json
from pathlib import Path

import httpx
import pytest

from backend.app.services.chunker import TextChunk
from backend.app.services.embeddings import OllamaEmbeddingService
from backend.app.services.vector_store import ChromaVectorStore


@pytest.mark.asyncio
async def test_ollama_embedding_service_batches_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_batches: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/embed"
        body = json.loads(request.content.decode("utf-8"))
        captured_batches.append(body["input"])
        vectors = [[float(i + 1), 0.5, 0.25] for i, _ in enumerate(body["input"])]
        return httpx.Response(200, json={"embeddings": vectors})

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient

    def patched_client(*args, **kwargs):
        kwargs["transport"] = transport
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", patched_client)

    service = OllamaEmbeddingService(
        base_url="http://127.0.0.1:11434",
        model="nomic-embed-text",
        batch_size=2,
    )
    vectors = await service.embed_texts(["alpha", "beta", "gamma"])

    assert captured_batches == [["alpha", "beta"], ["gamma"]]
    assert len(vectors) == 3
    assert vectors[0] == [1.0, 0.5, 0.25]


@pytest.mark.asyncio
async def test_ollama_embedding_service_handles_missing_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model not found"})

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient

    def patched_client(*args, **kwargs):
        kwargs["transport"] = transport
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", patched_client)

    service = OllamaEmbeddingService(base_url="http://127.0.0.1:11434")
    with pytest.raises(RuntimeError, match="not found in Ollama"):
        await service.embed_query("test")


def test_chroma_vector_store_insert_search_persist_and_delete(tmp_path: Path) -> None:
    chroma_dir = str(tmp_path / "chroma")
    store = ChromaVectorStore(persist_dir=chroma_dir, collection_name="unit_test")

    chunks = [
        TextChunk(
            chunk_id="docA_chunk_0000",
            document_id="docA",
            filename="alpha.pdf",
            page_number=1,
            chunk_index=0,
            text="Quarterly revenue reached 4.2 million dollars.",
            upload_timestamp="2026-12-01T00:00:00+00:00",
        ),
        TextChunk(
            chunk_id="docB_chunk_0000",
            document_id="docB",
            filename="beta.docx",
            page_number=2,
            chunk_index=0,
            text="Employee remote work stipend is 500 dollars per year.",
            upload_timestamp="2026-12-01T00:00:00+00:00",
        ),
    ]
    embeddings = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]

    inserted = store.upsert_chunks(chunks, embeddings)
    assert inserted == 2
    assert store.count() == 2

    # Re-open PersistentClient to verify persistence across restarts
    reopened = ChromaVectorStore(persist_dir=chroma_dir, collection_name="unit_test")
    assert reopened.count() == 2

    results = reopened.query(query_embedding=[0.98, 0.02, 0.0], top_k=2)
    assert len(results) == 2
    assert results[0].document_id == "docA"
    assert results[0].page_number == 1

    filtered = reopened.query(
        query_embedding=[0.98, 0.02, 0.0],
        top_k=2,
        document_ids=["docB"],
    )
    assert len(filtered) == 1
    assert filtered[0].document_id == "docB"

    deleted = reopened.delete_document("docA")
    assert deleted == 1
    assert reopened.count() == 1
    assert reopened.query(query_embedding=[1.0, 0.0, 0.0], top_k=5, document_ids=["docA"]) == []
