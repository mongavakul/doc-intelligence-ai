"""Local embedding generation via Ollama (nomic-embed-text)."""

import httpx


class OllamaEmbeddingService:
    """Async client for generating local text embeddings using Ollama."""

    def __init__(
        self,
        base_url: str,
        model: str = "nomic-embed-text",
        timeout_seconds: float = 120.0,
        batch_size: int = 16,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.batch_size = batch_size

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate vector embeddings for a list of strings in memory-safe batches."""
        if not texts:
            return []

        embeddings: list[list[float]] = []
        async with httpx.AsyncClient(
            base_url=self.base_url,
            timeout=self.timeout_seconds,
        ) as client:
            for idx in range(0, len(texts), self.batch_size):
                batch = texts[idx : idx + self.batch_size]
                batch_vectors = await self._embed_batch(client, batch)
                embeddings.extend(batch_vectors)
        return embeddings

    async def embed_query(self, query: str) -> list[float]:
        """Generate a single embedding vector for a search query."""
        vectors = await self.embed_texts([query])
        if not vectors:
            raise RuntimeError("Ollama returned empty embedding for query.")
        return vectors[0]

    async def _embed_batch(
        self, client: httpx.AsyncClient, batch: list[str]
    ) -> list[list[float]]:
        try:
            response = await client.post(
                "/api/embed",
                json={"model": self.model, "input": batch},
            )
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"Failed to connect to local Ollama at {self.base_url}: {exc}"
            ) from exc

        if response.status_code == 404:
            raise RuntimeError(
                f"Embedding model '{self.model}' or /api/embed endpoint not found in Ollama. "
                f"Ensure Ollama is updated and run: ollama pull {self.model}"
            )

        if response.status_code >= 400:
            raise RuntimeError(
                f"Ollama embedding request failed ({response.status_code}): {response.text}"
            )

        payload = response.json()
        vectors = payload.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(batch):
            raise RuntimeError("Unexpected embedding response format from Ollama.")
        return vectors
