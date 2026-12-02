"""Runtime settings manager combining env defaults with persisted DB overrides."""

from dataclasses import dataclass

from backend.app.core.config import Settings
from backend.app.database.repository import ConfigRepository
from backend.app.database.session import DatabaseManager
from backend.app.schemas.common import AppSettingsUpdateRequest


@dataclass
class RuntimeConfig:
    """Mutable runtime settings active in memory and persisted in SQL."""

    llm_model: str
    embed_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    temperature: float
    num_ctx: int


class RuntimeConfigManager:
    """Loads and persists mutable RAG/LLM configuration overrides."""

    def __init__(self, settings: Settings, db: DatabaseManager) -> None:
        self._settings = settings
        self._db = db
        self.current = RuntimeConfig(
            llm_model=settings.ollama_llm_model,
            embed_model=settings.ollama_embed_model,
            chunk_size=settings.default_chunk_size,
            chunk_overlap=settings.default_chunk_overlap,
            top_k=settings.default_top_k,
            temperature=settings.ollama_temperature,
            num_ctx=settings.ollama_num_ctx,
        )

    async def load_overrides(self) -> None:
        """Apply persisted overrides from the database on startup."""
        async with self._db.session() as session:
            repo = ConfigRepository(session)
            stored = await repo.get_all()

        if "llm_model" in stored and stored["llm_model"]:
            self.current.llm_model = stored["llm_model"]
        if "chunk_size" in stored:
            self.current.chunk_size = int(stored["chunk_size"])
        if "chunk_overlap" in stored:
            self.current.chunk_overlap = int(stored["chunk_overlap"])
        if "top_k" in stored:
            self.current.top_k = int(stored["top_k"])
        if "temperature" in stored:
            self.current.temperature = float(stored["temperature"])
        if "num_ctx" in stored:
            self.current.num_ctx = int(stored["num_ctx"])

    async def update(self, patch: AppSettingsUpdateRequest) -> RuntimeConfig:
        """Validate, apply, and persist partial configuration updates."""
        new_chunk_size = patch.chunk_size if patch.chunk_size is not None else self.current.chunk_size
        new_overlap = (
            patch.chunk_overlap if patch.chunk_overlap is not None else self.current.chunk_overlap
        )
        if new_overlap >= new_chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size.")

        updates: dict[str, str] = {}
        if patch.llm_model is not None:
            self.current.llm_model = patch.llm_model.strip()
            updates["llm_model"] = self.current.llm_model
        if patch.chunk_size is not None:
            self.current.chunk_size = new_chunk_size
            updates["chunk_size"] = str(self.current.chunk_size)
        if patch.chunk_overlap is not None:
            self.current.chunk_overlap = new_overlap
            updates["chunk_overlap"] = str(self.current.chunk_overlap)
        if patch.top_k is not None:
            self.current.top_k = patch.top_k
            updates["top_k"] = str(self.current.top_k)
        if patch.temperature is not None:
            self.current.temperature = patch.temperature
            updates["temperature"] = str(self.current.temperature)
        if patch.num_ctx is not None:
            self.current.num_ctx = patch.num_ctx
            updates["num_ctx"] = str(self.current.num_ctx)

        if updates:
            async with self._db.session() as session:
                repo = ConfigRepository(session)
                await repo.set_many(updates)

        return self.current
