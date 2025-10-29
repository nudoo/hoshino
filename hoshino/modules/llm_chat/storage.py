import asyncio
import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Sequence

try:  # pragma: no cover - optional dependency
    import aiosqlite
except Exception:  # pragma: no cover - if aiosqlite missing
    aiosqlite = None

LOGGER = logging.getLogger(__name__)

DATA_DIR = os.path.expanduser("~/.hoshino/llm_chat")
DB_PATH = os.path.join(DATA_DIR, "llm_chat.db")
JSON_DB_PATH = os.path.join(DATA_DIR, "llm_chat.json")


def _utc_now() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


@dataclass
class StorageDefaults:
    persona: str
    model: str
    temperature: float
    max_tokens: int


@dataclass
class GroupSettings:
    group_id: int
    enabled: bool
    persona: str
    model: str
    temperature: float
    max_tokens: int
    updated_at: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "group_id": self.group_id,
            "enabled": self.enabled,
            "persona": self.persona,
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "updated_at": self.updated_at,
        }


@dataclass
class MessageRecord:
    role: str
    content: str
    token_count: Optional[int]
    created_at: str

    def to_tuple(self, group_id: int) -> tuple:
        return group_id, self.role, self.content, self.token_count, self.created_at

    def to_dict(self) -> Dict[str, object]:
        return {
            "role": self.role,
            "content": self.content,
            "token_count": self.token_count,
            "created_at": self.created_at,
        }


class StorageError(RuntimeError):
    pass


class BaseStorage:
    async def init(self) -> None:
        raise NotImplementedError

    async def get_group_settings(self, group_id: int) -> GroupSettings:
        raise NotImplementedError

    async def set_group_enabled(self, group_id: int, enabled: bool) -> GroupSettings:
        raise NotImplementedError

    async def update_group_settings(
        self,
        group_id: int,
        *,
        persona: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> GroupSettings:
        raise NotImplementedError

    async def touch_group(self, group_id: int) -> None:
        raise NotImplementedError

    async def append_messages(self, group_id: int, records: Sequence[MessageRecord]) -> None:
        raise NotImplementedError

    async def get_recent_messages(self, group_id: int, limit: int) -> List[MessageRecord]:
        raise NotImplementedError

    async def clear_history(self, group_id: int) -> None:
        raise NotImplementedError

    async def prune_messages(self, group_id: int, max_keep: int) -> None:
        raise NotImplementedError

    async def count_messages(self, group_id: int) -> int:
        raise NotImplementedError


class SQLiteStorage(BaseStorage):
    def __init__(self, defaults: StorageDefaults) -> None:
        self._defaults = defaults
        self._initialized = False
        self._init_lock = asyncio.Lock()
        os.makedirs(DATA_DIR, exist_ok=True)

    async def init(self) -> None:
        if self._initialized:
            return
        async with self._init_lock:
            if self._initialized:
                return
            async with aiosqlite.connect(DB_PATH) as conn:  # type: ignore[arg-type]
                await conn.execute("PRAGMA journal_mode=WAL;")
                await conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS groups (
                        group_id INTEGER PRIMARY KEY,
                        enabled INTEGER NOT NULL DEFAULT 0,
                        persona TEXT NOT NULL,
                        model TEXT NOT NULL,
                        temp REAL NOT NULL,
                        max_tokens INTEGER NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                await conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS messages (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        group_id INTEGER NOT NULL,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        token_count INTEGER,
                        created_at TEXT NOT NULL,
                        FOREIGN KEY(group_id) REFERENCES groups(group_id)
                    )
                    """
                )
                await conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_messages_group_id ON messages(group_id, id)"
                )
                await conn.commit()
            self._initialized = True

    async def _ensure_init(self) -> None:
        if not self._initialized:
            await self.init()

    def _default_group(self, group_id: int) -> GroupSettings:
        return GroupSettings(
            group_id=group_id,
            enabled=False,
            persona=self._defaults.persona,
            model=self._defaults.model,
            temperature=self._defaults.temperature,
            max_tokens=self._defaults.max_tokens,
            updated_at=_utc_now(),
        )

    async def get_group_settings(self, group_id: int) -> GroupSettings:
        await self._ensure_init()
        async with aiosqlite.connect(DB_PATH) as conn:  # type: ignore[arg-type]
            conn.row_factory = aiosqlite.Row  # type: ignore[assignment]
            cursor = await conn.execute(
                "SELECT group_id, enabled, persona, model, temp, max_tokens, updated_at FROM groups WHERE group_id=?",
                (group_id,),
            )
            row = await cursor.fetchone()
            await cursor.close()
            if row:
                return GroupSettings(
                    group_id=row["group_id"],
                    enabled=bool(row["enabled"]),
                    persona=row["persona"],
                    model=row["model"],
                    temperature=float(row["temp"]),
                    max_tokens=int(row["max_tokens"]),
                    updated_at=row["updated_at"],
                )
        defaults = self._default_group(group_id)
        await self._insert_group(defaults)
        return defaults

    async def _insert_group(self, settings: GroupSettings) -> None:
        await self._ensure_init()
        async with aiosqlite.connect(DB_PATH) as conn:  # type: ignore[arg-type]
            await conn.execute(
                "INSERT OR REPLACE INTO groups (group_id, enabled, persona, model, temp, max_tokens, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    settings.group_id,
                    1 if settings.enabled else 0,
                    settings.persona,
                    settings.model,
                    settings.temperature,
                    settings.max_tokens,
                    settings.updated_at,
                ),
            )
            await conn.commit()

    async def set_group_enabled(self, group_id: int, enabled: bool) -> GroupSettings:
        await self._ensure_init()
        now = _utc_now()
        async with aiosqlite.connect(DB_PATH) as conn:  # type: ignore[arg-type]
            await conn.execute(
                "UPDATE groups SET enabled=?, updated_at=? WHERE group_id=?",
                (1 if enabled else 0, now, group_id),
            )
            await conn.commit()
        settings = await self.get_group_settings(group_id)
        return GroupSettings(**{**settings.to_dict(), "enabled": enabled, "updated_at": now})

    async def update_group_settings(
        self,
        group_id: int,
        *,
        persona: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> GroupSettings:
        await self._ensure_init()
        fields: List[str] = []
        params: List[object] = []
        if persona is not None:
            fields.append("persona=?")
            params.append(persona)
        if model is not None:
            fields.append("model=?")
            params.append(model)
        if temperature is not None:
            fields.append("temp=?")
            params.append(temperature)
        if max_tokens is not None:
            fields.append("max_tokens=?")
            params.append(max_tokens)
        now = _utc_now()
        fields.append("updated_at=?")
        params.append(now)
        params.append(group_id)
        async with aiosqlite.connect(DB_PATH) as conn:  # type: ignore[arg-type]
            await conn.execute(
                f"UPDATE groups SET {', '.join(fields)} WHERE group_id=?",
                tuple(params),
            )
            await conn.commit()
        return await self.get_group_settings(group_id)

    async def touch_group(self, group_id: int) -> None:
        await self._ensure_init()
        async with aiosqlite.connect(DB_PATH) as conn:  # type: ignore[arg-type]
            await conn.execute(
                "UPDATE groups SET updated_at=? WHERE group_id=?",
                (_utc_now(), group_id),
            )
            await conn.commit()

    async def append_messages(self, group_id: int, records: Sequence[MessageRecord]) -> None:
        if not records:
            return
        await self._ensure_init()
        async with aiosqlite.connect(DB_PATH) as conn:  # type: ignore[arg-type]
            await conn.executemany(
                "INSERT INTO messages (group_id, role, content, token_count, created_at) VALUES (?, ?, ?, ?, ?)",
                [record.to_tuple(group_id) for record in records],
            )
            await conn.commit()

    async def get_recent_messages(self, group_id: int, limit: int) -> List[MessageRecord]:
        await self._ensure_init()
        if limit <= 0:
            return []
        async with aiosqlite.connect(DB_PATH) as conn:  # type: ignore[arg-type]
            conn.row_factory = aiosqlite.Row  # type: ignore[assignment]
            cursor = await conn.execute(
                "SELECT role, content, token_count, created_at FROM messages WHERE group_id=? ORDER BY id DESC LIMIT ?",
                (group_id, limit),
            )
            rows = await cursor.fetchall()
            await cursor.close()
        rows.reverse()
        return [
            MessageRecord(
                role=row["role"],
                content=row["content"],
                token_count=row["token_count"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    async def clear_history(self, group_id: int) -> None:
        await self._ensure_init()
        async with aiosqlite.connect(DB_PATH) as conn:  # type: ignore[arg-type]
            await conn.execute("DELETE FROM messages WHERE group_id=?", (group_id,))
            await conn.commit()

    async def prune_messages(self, group_id: int, max_keep: int) -> None:
        await self._ensure_init()
        if max_keep <= 0:
            await self.clear_history(group_id)
            return
        async with aiosqlite.connect(DB_PATH) as conn:  # type: ignore[arg-type]
            await conn.execute(
                """
                DELETE FROM messages
                WHERE group_id=?
                  AND id NOT IN (
                        SELECT id FROM messages WHERE group_id=? ORDER BY id DESC LIMIT ?
                  )
                """,
                (group_id, group_id, max_keep),
            )
            await conn.commit()

    async def count_messages(self, group_id: int) -> int:
        await self._ensure_init()
        async with aiosqlite.connect(DB_PATH) as conn:  # type: ignore[arg-type]
            cursor = await conn.execute(
                "SELECT COUNT(1) FROM messages WHERE group_id=?",
                (group_id,),
            )
            row = await cursor.fetchone()
            await cursor.close()
        return int(row[0]) if row else 0


class JSONStorage(BaseStorage):
    def __init__(self, defaults: StorageDefaults) -> None:
        self._defaults = defaults
        self._lock = asyncio.Lock()
        self._data: Optional[Dict[str, object]] = None
        os.makedirs(DATA_DIR, exist_ok=True)

    async def init(self) -> None:
        async with self._lock:
            if self._data is None:
                self._data = await self._load()

    async def _load(self) -> Dict[str, object]:
        loop = asyncio.get_event_loop()

        def _read() -> Dict[str, object]:
            if not os.path.exists(JSON_DB_PATH):
                return {"groups": {}, "messages": {}, "message_seq": 0}
            try:
                with open(JSON_DB_PATH, "r", encoding="utf-8") as handle:
                    data = json.load(handle)
                    if not isinstance(data, dict):
                        raise ValueError("Invalid JSON structure")
                    data.setdefault("groups", {})
                    data.setdefault("messages", {})
                    data.setdefault("message_seq", 0)
                    return data
            except Exception as exc:  # pragma: no cover - defensive path
                LOGGER.warning("Failed to load JSON storage, resetting. %s", exc)
                return {"groups": {}, "messages": {}, "message_seq": 0}

        return await loop.run_in_executor(None, _read)

    async def _save(self) -> None:
        if self._data is None:
            return
        loop = asyncio.get_event_loop()

        def _write(data: Dict[str, object]) -> None:
            tmp_path = JSON_DB_PATH + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as handle:
                json.dump(data, handle, ensure_ascii=False, indent=2)
            os.replace(tmp_path, JSON_DB_PATH)

        await loop.run_in_executor(None, _write, self._data)

    async def _ensure_init(self) -> None:
        if self._data is None:
            await self.init()

    def _default_group(self, group_id: int) -> GroupSettings:
        return GroupSettings(
            group_id=group_id,
            enabled=False,
            persona=self._defaults.persona,
            model=self._defaults.model,
            temperature=self._defaults.temperature,
            max_tokens=self._defaults.max_tokens,
            updated_at=_utc_now(),
        )

    @property
    def _groups(self) -> Dict[str, Dict[str, object]]:
        assert self._data is not None
        return self._data.setdefault("groups", {})  # type: ignore[return-value]

    @property
    def _messages(self) -> Dict[str, List[Dict[str, object]]]:
        assert self._data is not None
        return self._data.setdefault("messages", {})  # type: ignore[return-value]

    def _next_seq(self) -> int:
        assert self._data is not None
        seq = int(self._data.get("message_seq", 0)) + 1
        self._data["message_seq"] = seq
        return seq

    async def get_group_settings(self, group_id: int) -> GroupSettings:
        await self._ensure_init()
        async with self._lock:
            assert self._data is not None
            key = str(group_id)
            group = self._groups.get(key)
            if group is None:
                settings = self._default_group(group_id)
                self._groups[key] = {
                    "enabled": False,
                    "persona": settings.persona,
                    "model": settings.model,
                    "temp": settings.temperature,
                    "max_tokens": settings.max_tokens,
                    "updated_at": settings.updated_at,
                }
                await self._save()
                return settings
            return GroupSettings(
                group_id=group_id,
                enabled=bool(group.get("enabled", False)),
                persona=str(group.get("persona", self._defaults.persona)),
                model=str(group.get("model", self._defaults.model)),
                temperature=float(group.get("temp", self._defaults.temperature)),
                max_tokens=int(group.get("max_tokens", self._defaults.max_tokens)),
                updated_at=str(group.get("updated_at", _utc_now())),
            )

    async def set_group_enabled(self, group_id: int, enabled: bool) -> GroupSettings:
        await self._ensure_init()
        current = await self.get_group_settings(group_id)
        now = _utc_now()
        async with self._lock:
            key = str(group_id)
            self._groups[key] = {
                "enabled": bool(enabled),
                "persona": current.persona,
                "model": current.model,
                "temp": current.temperature,
                "max_tokens": current.max_tokens,
                "updated_at": now,
            }
            await self._save()
        return GroupSettings(
            group_id=group_id,
            enabled=bool(enabled),
            persona=current.persona,
            model=current.model,
            temperature=current.temperature,
            max_tokens=current.max_tokens,
            updated_at=now,
        )

    async def update_group_settings(
        self,
        group_id: int,
        *,
        persona: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> GroupSettings:
        await self._ensure_init()
        current = await self.get_group_settings(group_id)
        new_persona = persona if persona is not None else current.persona
        new_model = model if model is not None else current.model
        new_temperature = temperature if temperature is not None else current.temperature
        new_max_tokens = max_tokens if max_tokens is not None else current.max_tokens
        now = _utc_now()
        async with self._lock:
            key = str(group_id)
            self._groups[key] = {
                "enabled": current.enabled,
                "persona": new_persona,
                "model": new_model,
                "temp": new_temperature,
                "max_tokens": new_max_tokens,
                "updated_at": now,
            }
            await self._save()
        return GroupSettings(
            group_id=group_id,
            enabled=current.enabled,
            persona=new_persona,
            model=new_model,
            temperature=new_temperature,
            max_tokens=new_max_tokens,
            updated_at=now,
        )

    async def touch_group(self, group_id: int) -> None:
        await self._ensure_init()
        await self.get_group_settings(group_id)
        now = _utc_now()
        async with self._lock:
            key = str(group_id)
            data = self._groups.get(key)
            if data is None:
                data = {
                    "enabled": False,
                    "persona": self._defaults.persona,
                    "model": self._defaults.model,
                    "temp": self._defaults.temperature,
                    "max_tokens": self._defaults.max_tokens,
                }
            data["updated_at"] = now
            self._groups[key] = data
            await self._save()

    async def append_messages(self, group_id: int, records: Sequence[MessageRecord]) -> None:
        if not records:
            return
        await self._ensure_init()
        async with self._lock:
            key = str(group_id)
            bucket = self._messages.setdefault(key, [])
            for record in records:
                bucket.append(
                    {
                        "id": self._next_seq(),
                        "role": record.role,
                        "content": record.content,
                        "token_count": record.token_count,
                        "created_at": record.created_at,
                    }
                )
            await self._save()

    async def get_recent_messages(self, group_id: int, limit: int) -> List[MessageRecord]:
        await self._ensure_init()
        if limit <= 0:
            return []
        async with self._lock:
            key = str(group_id)
            bucket = list(self._messages.get(key, []))
        bucket.sort(key=lambda item: item.get("id", 0))
        recent = bucket[-limit:]
        return [
            MessageRecord(
                role=str(item.get("role", "user")),
                content=str(item.get("content", "")),
                token_count=item.get("token_count"),
                created_at=str(item.get("created_at", _utc_now())),
            )
            for item in recent
        ]

    async def clear_history(self, group_id: int) -> None:
        await self._ensure_init()
        async with self._lock:
            key = str(group_id)
            self._messages[key] = []
            await self._save()

    async def prune_messages(self, group_id: int, max_keep: int) -> None:
        await self._ensure_init()
        async with self._lock:
            key = str(group_id)
            bucket = self._messages.get(key, [])
            if max_keep <= 0:
                self._messages[key] = []
            elif len(bucket) > max_keep:
                bucket.sort(key=lambda item: item.get("id", 0))
                self._messages[key] = bucket[-max_keep:]
            await self._save()

    async def count_messages(self, group_id: int) -> int:
        await self._ensure_init()
        async with self._lock:
            key = str(group_id)
            return len(self._messages.get(key, []))


def create_storage(defaults: StorageDefaults) -> BaseStorage:
    os.makedirs(DATA_DIR, exist_ok=True)
    if aiosqlite is not None:
        LOGGER.info("llm_chat.storage using SQLite backend at %s", DB_PATH)
        return SQLiteStorage(defaults)
    LOGGER.warning("aiosqlite not available, llm_chat.storage falling back to JSON backend at %s", JSON_DB_PATH)
    return JSONStorage(defaults)
