"""Repository classes isolating SQL persistence from business services."""

from datetime import UTC, datetime

from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.models.entities import (
    AppConfigRecord,
    ChatMessageRecord,
    ChatSessionRecord,
    DocumentRecord,
)


class DocumentRepository:
    """CRUD operations for DocumentRecord entities."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(self, record: DocumentRecord) -> DocumentRecord:
        self.session.add(record)
        await self.session.flush()
        return record

    async def get_by_id(self, doc_id: str) -> DocumentRecord | None:
        stmt = select(DocumentRecord).where(DocumentRecord.id == doc_id)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_hash(self, content_hash: str) -> DocumentRecord | None:
        stmt = select(DocumentRecord).where(DocumentRecord.content_hash == content_hash)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_many_by_ids(self, doc_ids: list[str]) -> list[DocumentRecord]:
        if not doc_ids:
            return []
        stmt = select(DocumentRecord).where(DocumentRecord.id.in_(doc_ids))
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def list_all(self) -> list[DocumentRecord]:
        stmt = select(DocumentRecord).order_by(desc(DocumentRecord.created_at))
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def delete(self, record: DocumentRecord) -> None:
        await self.session.delete(record)
        await self.session.flush()


class ChatRepository:
    """CRUD operations for conversational sessions and messages."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_or_create_session(
        self, session_id: str, title: str = "New Conversation"
    ) -> ChatSessionRecord:
        stmt = select(ChatSessionRecord).where(ChatSessionRecord.id == session_id)
        result = await self.session.execute(stmt)
        chat_session = result.scalar_one_or_none()
        if chat_session is None:
            chat_session = ChatSessionRecord(id=session_id, title=title)
            self.session.add(chat_session)
            await self.session.flush()
        return chat_session

    async def get_session(self, session_id: str) -> ChatSessionRecord | None:
        stmt = select(ChatSessionRecord).where(ChatSessionRecord.id == session_id)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_sessions(self) -> list[ChatSessionRecord]:
        stmt = select(ChatSessionRecord).order_by(desc(ChatSessionRecord.updated_at))
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        sources_json: str | None = None,
    ) -> ChatMessageRecord:
        chat_session = await self.get_or_create_session(session_id)
        chat_session.updated_at = datetime.now(UTC)
        msg = ChatMessageRecord(
            session_id=session_id,
            role=role,
            content=content,
            sources_json=sources_json,
        )
        self.session.add(msg)
        await self.session.flush()
        return msg

    async def get_messages(
        self, session_id: str, limit: int | None = None
    ) -> list[ChatMessageRecord]:
        stmt = (
            select(ChatMessageRecord)
            .where(ChatMessageRecord.session_id == session_id)
            .order_by(ChatMessageRecord.id)
        )
        result = await self.session.execute(stmt)
        messages = list(result.scalars().all())
        if limit is not None and limit > 0:
            return messages[-limit:]
        return messages

    async def delete_session(self, session_id: str) -> bool:
        chat_session = await self.get_session(session_id)
        if chat_session is None:
            return False
        await self.session.delete(chat_session)
        await self.session.flush()
        return True


class ConfigRepository:
    """Key-value persistence for runtime settings overrides."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_all(self) -> dict[str, str]:
        stmt = select(AppConfigRecord)
        result = await self.session.execute(stmt)
        return {row.key: row.value for row in result.scalars().all()}

    async def set_many(self, values: dict[str, str]) -> None:
        for key, value in values.items():
            existing = await self.session.get(AppConfigRecord, key)
            if existing is None:
                self.session.add(AppConfigRecord(key=key, value=value))
            else:
                existing.value = value
        await self.session.flush()
