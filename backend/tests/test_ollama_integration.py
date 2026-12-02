"""Live integration tests against local Ollama (nomic-embed-text + qwen3.5:4b).

Run explicitly with:
    RUN_OLLAMA_INTEGRATION=1 .venv/bin/pytest -m integration
"""

import os
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from backend.app.core.config import Settings
from backend.main import create_app
from backend.tests.conftest import make_pdf_bytes

pytestmark = pytest.mark.integration


def _skip_unless_enabled() -> None:
    if os.getenv("RUN_OLLAMA_INTEGRATION") != "1":
        pytest.skip("Set RUN_OLLAMA_INTEGRATION=1 to run live Ollama integration tests.")


def test_live_ollama_end_to_end_rag(tmp_path: Path) -> None:
    _skip_unless_enabled()

    settings = Settings(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'live.db'}",
        chroma_persist_dir=str(tmp_path / "chroma"),
        chroma_collection_name="live_test_chunks",
        upload_dir=str(tmp_path / "uploads"),
        ollama_timeout_seconds=120.0,
    )
    app = create_app(settings=settings)

    with TestClient(app) as client:
        health = client.get("/api/health").json()
        if not health["ollama_reachable"]:
            pytest.skip("Local Ollama server is not reachable.")
        assert health["embed_model_available"], f"Missing embed model: {health['embed_model']}"
        assert health["llm_model_available"], f"Missing LLM model: {health['llm_model']}"

        pdf_bytes = make_pdf_bytes(
            [
                "Project Aurora uses a strict 30-day invoice payment window and is hosted in Zurich.",
                "Project Aurora disaster recovery RPO is 15 minutes and RTO is 1 hour.",
            ]
        )
        upload = client.post(
            "/api/documents/upload",
            files={"file": ("aurora_spec.pdf", pdf_bytes, "application/pdf")},
        )
        assert upload.status_code == 201, upload.text
        doc_id = upload.json()["id"]

        ask = client.post(
            "/api/chat/ask",
            json={
                "question": "What is the disaster recovery RPO and RTO for Project Aurora?",
                "document_ids": [doc_id],
            },
        )
        assert ask.status_code == 200, ask.text
        payload = ask.json()
        assert "15" in payload["answer"]
        assert payload["sources"]
        assert payload["sources"][0]["page_number"] == 2

        deleted = client.delete(f"/api/documents/{doc_id}")
        assert deleted.status_code == 200
        assert deleted.json()["deleted_vectors"] >= 1
