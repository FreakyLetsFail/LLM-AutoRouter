"""Bounded text conversations. No database transaction spans model inference."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

Messages = list[dict[str, str]]


class SessionBusy(RuntimeError):
    """A turn for this session is already running."""


class SessionUnavailable(RuntimeError):
    """The store cannot currently serve the request."""


@dataclass
class Session:
    messages: Messages
    previous_tier: str | None
    _turn: tuple[str, str | None] | None = field(default=None, init=False, repr=False)

    def commit(self, tier: str, assistant: str | None = None) -> None:
        """Stage a successful turn. Exiting with an exception still aborts it."""
        self._turn = (tier, assistant)


def _split(messages: Messages) -> tuple[Messages, Messages]:
    start = 0
    while start < len(messages) and messages[start]["role"] in ("system", "developer"):
        start += 1
    return messages[:start], messages[start:]


def _recent(history: Messages, count: int, chars: int) -> Messages:
    """Keep a contiguous suffix starting at a user turn, never half an answer."""
    start = len(history)
    for i in range(len(history) - 1, -1, -1):
        count -= 1
        chars -= len(history[i]["content"])
        if count < 0 or chars < 0:
            break
        if history[i]["role"] == "user":
            start = i
    return history[start:]


class SessionStore:
    """One process per store. SQLite holds either an in-memory or durable history."""

    def __init__(
        self,
        *,
        ttl_seconds: int = 1800,
        max_count: int = 1024,
        max_messages: int = 32,
        max_chars: int = 32768,
        db: str | None = None,
    ):
        if min(ttl_seconds, max_count, max_messages, max_chars) < 1:
            raise ValueError("Session limits must be positive")
        self.ttl_seconds = ttl_seconds
        self.max_count = max_count
        self.max_messages = max_messages
        self.max_chars = max_chars
        self._active: set[str] = set()
        self._lock = threading.Lock()
        try:
            self._db = sqlite3.connect(
                db or ":memory:", timeout=0, check_same_thread=False
            )
            try:
                with self._db:
                    # Fail at startup if another process owns this history file.
                    self._db.execute("PRAGMA locking_mode=EXCLUSIVE")
                    self._db.execute("BEGIN EXCLUSIVE")
                    self._db.execute("PRAGMA secure_delete=ON")
                    self._db.execute(
                        "CREATE TABLE IF NOT EXISTS sessions ("
                        "id TEXT PRIMARY KEY, updated REAL NOT NULL, "
                        "tier TEXT NOT NULL, messages TEXT NOT NULL)"
                    )
                    self._db.execute(
                        "CREATE INDEX IF NOT EXISTS expiry ON sessions(updated)"
                    )
                    self._db.create_function("active", 1, self._active.__contains__)
                    self._expire()
                    self._evict()
            except Exception:
                self._db.close()
                raise
        except sqlite3.Error as exc:
            raise SessionUnavailable("Cannot open session store") from exc

    @classmethod
    def from_env(cls) -> SessionStore:
        return cls(
            ttl_seconds=int(os.getenv("SESSION_TTL_SECONDS", "1800")),
            max_count=int(os.getenv("SESSION_MAX_COUNT", "1024")),
            max_messages=int(os.getenv("SESSION_MAX_MESSAGES", "32")),
            max_chars=int(os.getenv("SESSION_MAX_CHARS", "32768")),
            db=os.getenv("SESSION_DB"),
        )

    @staticmethod
    def _key(session_id: str) -> str:
        if not session_id.strip() or len(session_id) > 512:
            raise ValueError("Invalid session ID")
        return hashlib.sha256(session_id.encode()).hexdigest()

    @contextmanager
    def _transaction(self, *, reserve: str | None = None) -> Iterator[None]:
        with self._lock:
            if reserve is not None:
                if reserve in self._active:
                    raise SessionBusy("A turn is already in progress")
                if len(self._active) >= self.max_count:
                    raise SessionUnavailable("All session slots are busy")
            try:
                with self._db:
                    self._expire()
                    yield
                if reserve is not None:
                    self._active.add(reserve)
            except sqlite3.Error as exc:
                raise SessionUnavailable("Session storage failed") from exc

    def _expire(self) -> None:
        self._db.execute(
            "DELETE FROM sessions WHERE updated <= ?", (time.time() - self.ttl_seconds,)
        )

    def _evict(self) -> None:
        excess = (
            self._db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
            - self.max_count
        )
        if excess > 0:
            self._db.execute(
                "DELETE FROM sessions WHERE id IN (SELECT id FROM sessions "
                "WHERE NOT active(id) ORDER BY updated, rowid LIMIT ?)",
                (excess,),
            )

    def _merge(
        self, incoming: Messages, previous: Messages, tier: str | None
    ) -> Session:
        prefix, turns = _split(incoming)
        saved_prefix, history = _split(previous)
        if len(turns) != 1 or turns[0]["role"] != "user":
            # A caller-managed transcript wins over server memory, including edits.
            prior = next((m for m in reversed(turns[:-1]) if m["role"] == "user"), None)
            last = next((m for m in reversed(history) if m["role"] == "user"), None)
            return Session(incoming, tier if prior and prior == last else None)

        # The current input is never truncated. Only add what fits around it.
        count = self.max_messages - len(incoming)
        chars = self.max_chars - sum(len(m["content"]) for m in incoming)
        if not prefix:
            count -= len(saved_prefix)
            chars -= sum(len(m["content"]) for m in saved_prefix)
            if count >= 0 and chars >= 0:
                prefix = saved_prefix
        return Session(prefix + _recent(history, count, chars) + turns, tier)

    def _save(
        self, key: str, messages: Messages, tier: str, assistant: str | None
    ) -> None:
        prefix, history = _split(messages)
        if assistant is not None:
            history.append({"role": "assistant", "content": assistant})
        count = self.max_messages - len(prefix)
        chars = self.max_chars - sum(len(m["content"]) for m in prefix)
        retained = _recent(history, count, chars)
        saved = prefix + retained if count >= 0 and chars >= 0 else []
        encoded = json.dumps(saved, ensure_ascii=False, separators=(",", ":"))
        with self._transaction():
            self._db.execute(
                "INSERT OR REPLACE INTO sessions (id, updated, tier, messages) VALUES (?, ?, ?, ?)",
                (key, time.time(), tier, encoded),
            )
            self._evict()

    @contextmanager
    def context(self, session_id: str | None, messages: Messages) -> Iterator[Session]:
        if not messages:
            raise ValueError("Messages required")
        incoming = [{"role": m["role"], "content": m["content"]} for m in messages]
        if session_id is None:
            yield Session(incoming, None)
            return

        key = self._key(session_id)
        with self._transaction(reserve=key):
            row = self._db.execute(
                "SELECT tier, messages FROM sessions WHERE id = ?", (key,)
            ).fetchone()
        try:
            session = (
                self._merge(incoming, json.loads(row[1]), row[0])
                if row
                else Session(incoming, None)
            )
            yield session
            if session._turn is not None:
                self._save(key, session.messages, *session._turn)
        finally:
            with self._lock:
                self._active.remove(key)

    def delete(self, session_id: str) -> bool:
        key = self._key(session_id)
        with self._transaction():
            if key in self._active:
                raise SessionBusy("A turn is already in progress")
            return (
                self._db.execute("DELETE FROM sessions WHERE id = ?", (key,)).rowcount
                > 0
            )

    def close(self) -> None:
        with self._lock:
            self._db.close()
