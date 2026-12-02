"""Shared pytest fixtures, synthetic document builders, and deterministic Ollama mocks."""

from collections.abc import Iterator
import hashlib
from io import BytesIO
import math
from pathlib import Path

import docx
from fastapi.testclient import TestClient
import pymupdf
import pytest

from backend.app.api.dependencies import build_container
from backend.app.core.config import Settings
from backend.main import create_app


class MockEmbeddingService:
    """Deterministic local embedding mock using hashed token projection."""

    def __init__(self, dims: int = 64) -> None:
        self.dims = dims
        self.model = "mock-nomic-embed-text"

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dims
        tokens = [t.strip(".,!?:;()[]{}\"'").lower() for t in text.split()]
        for token in tokens:
            if not token:
                continue
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % self.dims
            sign = 1.0 if digest[2] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    async def embed_query(self, query: str) -> list[float]:
        return self._embed_one(query)


class MockLLMService:
    """Deterministic local LLM mock that inspects grounded context and logs prompts."""

    def __init__(self, available_models: list[str] | None = None) -> None:
        self.model = "qwen3.5:4b"
        self.available_models = available_models or ["qwen3.5:4b", "nomic-embed-text"]
        self.calls: list[list[dict[str, str]]] = []

    async def chat(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float | None = None,
        num_ctx: int | None = None,
    ) -> str:
        self.calls.append(messages)
        last_user = messages[-1]["content"]
        if "Summarize document" in last_user:
            return "- Concise summary grounded in retrieved pages [sample, p. 1]."
        if "overall synthesis" in last_user:
            return "Overall synthesis combining key points across the selected documents."
        if "Compare the following documents" in last_user:
            return (
                "### Key Similarities\nBoth documents outline clear operational policies.\n\n"
                "### Key Differences\nSpecific limits and timelines differ across files."
            )
        if "UNAVAILABLE_SENTINEL" in last_user:
            return "I could not find this information in the uploaded documents."
        return (
            "Based on the uploaded documents, the requested details are documented "
            "in the retrieved passages [sample.pdf, p. 1]."
        )

    async def list_models(self) -> list[str]:
        return list(self.available_models)

    async def is_reachable(self) -> bool:
        return True


def make_pdf_bytes(pages: list[str]) -> bytes:
    """Create a real multi-page PDF in memory using PyMuPDF."""
    doc = pymupdf.open()
    for page_text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(72, 72, 540, 720), page_text, fontsize=11)
    raw = doc.tobytes()
    doc.close()
    return raw


def make_docx_bytes(paragraphs: list[str], add_page_break_after_first: bool = False) -> bytes:
    """Create a real DOCX document in memory using python-docx."""
    document = docx.Document()
    for idx, text in enumerate(paragraphs):
        document.add_paragraph(text)
        if add_page_break_after_first and idx == 0 and len(paragraphs) > 1:
            document.add_page_break()
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


@pytest.fixture
def isolated_settings(tmp_path: Path) -> Settings:
    """Return Settings pointing all storage to a temporary test directory."""
    db_file = tmp_path / "test.db"
    return Settings(
        database_url=f"sqlite+aiosqlite:///{db_file}",
        chroma_persist_dir=str(tmp_path / "chroma"),
        chroma_collection_name="test_chunks",
        upload_dir=str(tmp_path / "uploads"),
        max_upload_size_mb=1,
        default_chunk_size=300,
        default_chunk_overlap=50,
    )


@pytest.fixture
def mock_llm() -> MockLLMService:
    return MockLLMService()


@pytest.fixture
def mock_embeddings() -> MockEmbeddingService:
    return MockEmbeddingService()


@pytest.fixture
def api_client(
    isolated_settings: Settings,
    mock_embeddings: MockEmbeddingService,
    mock_llm: MockLLMService,
) -> Iterator[TestClient]:
    """FastAPI TestClient backed by temp SQLite/Chroma and mocked Ollama."""
    container = build_container(
        settings=isolated_settings,
        embeddings=mock_embeddings,  # type: ignore[arg-type]
        llm=mock_llm,  # type: ignore[arg-type]
    )
    app = create_app(settings=isolated_settings, container=container)
    with TestClient(app) as client:
        yield client
