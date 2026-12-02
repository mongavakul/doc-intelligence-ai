"""Local LLM inference client powered by Ollama (default: qwen3.5:4b)."""

import re

import httpx

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class OllamaLLMService:
    """Async chat client for local Ollama inference."""

    def __init__(
        self,
        base_url: str,
        model: str = "qwen3.5:4b",
        timeout_seconds: float = 120.0,
        num_ctx: int = 4096,
        temperature: float = 0.1,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.num_ctx = num_ctx
        self.temperature = temperature

    async def chat(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float | None = None,
        num_ctx: int | None = None,
    ) -> str:
        """Send a chat completion request to local Ollama and return clean text."""
        selected_model = model or self.model
        payload = {
            "model": selected_model,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": {
                "temperature": self.temperature if temperature is None else temperature,
                "num_ctx": self.num_ctx if num_ctx is None else num_ctx,
            },
        }

        try:
            async with httpx.AsyncClient(
                base_url=self.base_url,
                timeout=self.timeout_seconds,
            ) as client:
                response = await client.post("/api/chat", json=payload)
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"Failed to reach local Ollama at {self.base_url}: {exc}"
            ) from exc

        if response.status_code == 404:
            raise RuntimeError(
                f"LLM model '{selected_model}' not found in local Ollama. "
                f"Pull it with: ollama pull {selected_model}"
            )

        if response.status_code >= 400:
            raise RuntimeError(
                f"Ollama chat request failed ({response.status_code}): {response.text}"
            )

        data = response.json()
        message = data.get("message") or {}
        content = (message.get("content") or "").strip()
        if not content and message.get("thinking"):
            content = str(message["thinking"]).strip()

        cleaned = _THINK_BLOCK_RE.sub("", content).strip()
        if not cleaned:
            raise RuntimeError("Ollama returned an empty response.")
        return cleaned

    async def list_models(self) -> list[str]:
        """List locally available Ollama model tags."""
        try:
            async with httpx.AsyncClient(
                base_url=self.base_url,
                timeout=5.0,
            ) as client:
                response = await client.get("/api/tags")
            if response.status_code != 200:
                return []
            models = response.json().get("models") or []
            return [str(item["name"]) for item in models if "name" in item]
        except httpx.HTTPError:
            return []

    async def is_reachable(self) -> bool:
        """Check whether local Ollama HTTP API is reachable."""
        try:
            async with httpx.AsyncClient(
                base_url=self.base_url,
                timeout=3.0,
            ) as client:
                response = await client.get("/api/tags")
            return response.status_code == 200
        except httpx.HTTPError:
            return False
