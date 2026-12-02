"""Persistent ChromaDB vector storage and semantic retrieval."""

import chromadb
from chromadb.config import Settings as ChromaSettings

from backend.app.schemas.search import SourcePassage
from backend.app.services.chunker import TextChunk


class ChromaVectorStore:
    """Manages persistent vector storage and similarity search via ChromaDB."""

    def __init__(self, persist_dir: str, collection_name: str) -> None:
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_chunks(
        self, chunks: list[TextChunk], embeddings: list[list[float]]
    ) -> int:
        """Store or update document chunk vectors and metadata."""
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings lists must have equal length.")
        if not chunks:
            return 0

        ids = [chunk.chunk_id for chunk in chunks]
        documents = [chunk.text for chunk in chunks]
        metadatas = [
            {
                "document_id": chunk.document_id,
                "filename": chunk.filename,
                "page_number": chunk.page_number,
                "chunk_id": chunk.chunk_id,
                "chunk_index": chunk.chunk_index,
                "upload_timestamp": chunk.upload_timestamp,
            }
            for chunk in chunks
        ]
        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(chunks)

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        document_ids: list[str] | None = None,
    ) -> list[SourcePassage]:
        """Return the top-k semantically similar passages."""
        total = self.collection.count()
        if total == 0:
            return []

        where_filter = self._build_where_filter(document_ids)
        n_results = min(top_k, total)

        raw = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        ids_list = (raw.get("ids") or [[]])[0]
        docs_list = (raw.get("documents") or [[]])[0]
        metas_list = (raw.get("metadatas") or [[]])[0]
        dists_list = (raw.get("distances") or [[]])[0]

        passages: list[SourcePassage] = []
        for chunk_id, text, meta, dist in zip(ids_list, docs_list, metas_list, dists_list):
            if meta is None or text is None:
                continue
            # Cosine distance ranges [0, 2]; convert to bounded [0, 1] similarity
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            passages.append(
                SourcePassage(
                    chunk_id=str(meta.get("chunk_id", chunk_id)),
                    document_id=str(meta["document_id"]),
                    filename=str(meta["filename"]),
                    page_number=int(meta["page_number"]),
                    chunk_index=int(meta["chunk_index"]),
                    text=text,
                    score=round(similarity, 4),
                    upload_timestamp=meta.get("upload_timestamp"),
                )
            )
        return passages

    def get_document_chunks(
        self, document_id: str, limit: int = 30
    ) -> list[SourcePassage]:
        """Fetch ordered chunks belonging to a single document (e.g. for summarization)."""
        raw = self.collection.get(
            where={"document_id": document_id},
            include=["documents", "metadatas"],
        )
        ids_list = raw.get("ids") or []
        docs_list = raw.get("documents") or []
        metas_list = raw.get("metadatas") or []

        passages: list[SourcePassage] = []
        for chunk_id, text, meta in zip(ids_list, docs_list, metas_list):
            if meta is None or text is None:
                continue
            passages.append(
                SourcePassage(
                    chunk_id=str(meta.get("chunk_id", chunk_id)),
                    document_id=str(meta["document_id"]),
                    filename=str(meta["filename"]),
                    page_number=int(meta["page_number"]),
                    chunk_index=int(meta["chunk_index"]),
                    text=text,
                    score=1.0,
                    upload_timestamp=meta.get("upload_timestamp"),
                )
            )

        passages.sort(key=lambda item: (item.page_number, item.chunk_index))
        return passages[:limit]

    def delete_document(self, document_id: str) -> int:
        """Delete all vector chunks belonging to a given document ID."""
        existing = self.collection.get(where={"document_id": document_id}, include=[])
        ids_to_delete = existing.get("ids") or []
        if not ids_to_delete:
            return 0
        self.collection.delete(ids=ids_to_delete)
        return len(ids_to_delete)

    def count(self) -> int:
        """Return total stored vector chunks."""
        return int(self.collection.count())

    @staticmethod
    def _build_where_filter(document_ids: list[str] | None) -> dict | None:
        if not document_ids:
            return None
        unique_ids = list(dict.fromkeys(document_ids))
        if len(unique_ids) == 1:
            return {"document_id": unique_ids[0]}
        return {"document_id": {"$in": unique_ids}}
