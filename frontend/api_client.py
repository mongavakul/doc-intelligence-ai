"""HTTP client wrapper for communicating with the DocuIntelligence FastAPI backend."""

from typing import Any

import httpx


class BackendAPIError(Exception):
    """Raised when the FastAPI backend returns an error or is unreachable."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        self.status_code = status_code
        super().__init__(message)


class DocuIntelligenceClient:
    """Synchronous HTTP client used by the Streamlit UI."""

    def __init__(self, base_url: str = "http://127.0.0.1:8000", timeout: float = 120.0) -> None:
        self.api_base = f"{base_url.rstrip('/')}/api"
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        url = f"{self.api_base}{path}"
        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.request(method, url, **kwargs)
        except httpx.HTTPError as exc:
            raise BackendAPIError(
                f"Unable to connect to backend API at {self.api_base}. "
                f"Ensure FastAPI is running. ({exc})"
            ) from exc

        if response.status_code == 204:
            return None

        if response.status_code >= 400:
            detail = response.text
            try:
                payload = response.json()
                detail = payload.get("detail", detail)
            except ValueError:
                pass
            raise BackendAPIError(str(detail), status_code=response.status_code)

        return response.json()

    def get_health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def list_documents(self) -> dict[str, Any]:
        return self._request("GET", "/documents")

    def get_document(self, doc_id: str) -> dict[str, Any]:
        return self._request("GET", f"/documents/{doc_id}")

    def upload_document(
        self,
        filename: str,
        content: bytes,
        auto_process: bool = True,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> dict[str, Any]:
        data: dict[str, str] = {"auto_process": str(auto_process).lower()}
        if chunk_size is not None:
            data["chunk_size"] = str(chunk_size)
        if chunk_overlap is not None:
            data["chunk_overlap"] = str(chunk_overlap)
        files = {"file": (filename, content)}
        return self._request("POST", "/documents/upload", files=files, data=data)

    def process_document(
        self,
        doc_id: str,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if chunk_size is not None:
            payload["chunk_size"] = chunk_size
        if chunk_overlap is not None:
            payload["chunk_overlap"] = chunk_overlap
        return self._request("POST", f"/documents/{doc_id}/process", json=payload)

    def delete_document(self, doc_id: str) -> dict[str, Any]:
        return self._request("DELETE", f"/documents/{doc_id}")

    def search(
        self,
        query: str,
        top_k: int = 5,
        document_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/search",
            json={"query": query, "top_k": top_k, "document_ids": document_ids},
        )

    def ask_question(
        self,
        question: str,
        session_id: str | None = None,
        document_ids: list[str] | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/chat/ask",
            json={
                "question": question,
                "session_id": session_id,
                "document_ids": document_ids,
                "top_k": top_k,
            },
        )

    def compare_documents(
        self,
        document_ids: list[str],
        topic: str,
        top_k_per_doc: int = 4,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/chat/compare",
            json={
                "document_ids": document_ids,
                "topic": topic,
                "top_k_per_doc": top_k_per_doc,
            },
        )

    def list_chat_sessions(self) -> list[dict[str, Any]]:
        return self._request("GET", "/chat/sessions")

    def get_chat_history(self, session_id: str) -> dict[str, Any]:
        return self._request("GET", f"/chat/sessions/{session_id}")

    def delete_chat_session(self, session_id: str) -> None:
        self._request("DELETE", f"/chat/sessions/{session_id}")

    def summarize_documents(
        self,
        document_ids: list[str],
        focus: str | None = None,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/summaries",
            json={
                "document_ids": document_ids,
                "focus": focus or None,
                "force_refresh": force_refresh,
            },
        )

    def get_settings(self) -> dict[str, Any]:
        return self._request("GET", "/settings")

    def update_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        return self._request("PATCH", "/settings", json=updates)
