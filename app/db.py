"""PostgreSQL layer: connection pool, chat-history checkpointer, session registry.

Memory 1 (chat history) is stored by LangGraph's `PostgresSaver`, which
checkpoints the full message list of a thread after every turn. The thread id
is our session id, so resuming a session is just replaying its checkpoint.

Alongside the checkpoint tables we keep a small `chat_sessions` registry so the
UI can list a user's previous conversations. LangGraph does not track ownership
of threads, and we need that to scope the sidebar to one user.
"""

from __future__ import annotations

import atexit
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg_pool import ConnectionPool

from app.config import get_settings

# One statement per entry: psycopg sends these over the extended query
# protocol, which rejects multiple commands in a single execute().
_SESSION_DDL = (
    """
    CREATE TABLE IF NOT EXISTS chat_sessions (
        session_id     UUID        PRIMARY KEY,
        user_id        TEXT,
        title          TEXT        NOT NULL DEFAULT 'New chat',
        fact_count     INTEGER     NOT NULL DEFAULT 0,
        created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
        last_active_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS chat_sessions_user_idx
        ON chat_sessions (user_id, last_active_at DESC)
    """,
)


@dataclass(frozen=True)
class SessionRecord:
    session_id: str
    user_id: str | None
    title: str
    fact_count: int
    created_at: datetime
    last_active_at: datetime


@lru_cache(maxsize=1)
def get_pool() -> ConnectionPool:
    """Return the process-wide connection pool.

    `autocommit` is required by PostgresSaver. `prepare_threshold=0` disables
    prepared statements, without which the pool breaks against connection
    poolers running in transaction mode (Supabase port 6543, PgBouncer).
    """
    settings = get_settings()
    pool = ConnectionPool(
        conninfo=settings.database_url,
        min_size=1,
        max_size=10,
        max_idle=300,
        kwargs={"autocommit": True, "prepare_threshold": 0},
        open=True,
    )
    atexit.register(pool.close)
    return pool


@lru_cache(maxsize=1)
def get_checkpointer() -> PostgresSaver:
    """Return the chat-history checkpointer, creating its tables on first use."""
    saver = PostgresSaver(get_pool())
    saver.setup()
    return saver


@lru_cache(maxsize=1)
def init_schema() -> None:
    """Create the application's own tables. Idempotent and safe to call often."""
    get_checkpointer()  # creates LangGraph's checkpoint tables
    with get_pool().connection() as conn:
        for statement in _SESSION_DDL:
            conn.execute(statement)


def record_turn(
    session_id: str, user_id: str | None, fact_count: int, first_message: str
) -> None:
    """Register a session on its first turn, or bump its activity thereafter.

    Registration is deliberately lazy. A session that was created but never
    spoken to is not a conversation, and writing a row at creation time would
    fill the user's sidebar with empty "New chat" entries every time they
    switched user or clicked New chat.

    On insert the first message becomes the title; later turns only move
    `last_active_at`, so the title stays put and `fact_count` keeps recording
    how much personalized knowledge the session actually started with.
    """
    with get_pool().connection() as conn:
        conn.execute(
            """
            INSERT INTO chat_sessions (session_id, user_id, title, fact_count)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (session_id) DO UPDATE
               SET last_active_at = now()
            """,
            (session_id, user_id, first_message[:120], fact_count),
        )


def list_sessions(user_id: str | None, limit: int = 25) -> list[SessionRecord]:
    """List a user's sessions, most recently active first.

    Anonymous sessions (`user_id IS NULL`) are deliberately not listed: with no
    identity to scope them to, showing them would leak one visitor's history to
    the next.
    """
    if not user_id:
        return []
    with get_pool().connection() as conn:
        rows = conn.execute(
            """
            SELECT session_id, user_id, title, fact_count, created_at, last_active_at
              FROM chat_sessions
             WHERE user_id = %s
             ORDER BY last_active_at DESC
             LIMIT %s
            """,
            (user_id, limit),
        ).fetchall()
    return [_to_record(row) for row in rows]


def get_session(session_id: str) -> SessionRecord | None:
    with get_pool().connection() as conn:
        row = conn.execute(
            """
            SELECT session_id, user_id, title, fact_count, created_at, last_active_at
              FROM chat_sessions
             WHERE session_id = %s
            """,
            (session_id,),
        ).fetchone()
    return _to_record(row) if row else None


def delete_session(session_id: str) -> None:
    """Remove a session from the registry and drop its chat history."""
    get_checkpointer().delete_thread(session_id)
    with get_pool().connection() as conn:
        conn.execute("DELETE FROM chat_sessions WHERE session_id = %s", (session_id,))


def _to_record(row: Iterable) -> SessionRecord:
    session_id, user_id, title, fact_count, created_at, last_active_at = row
    return SessionRecord(
        session_id=str(session_id),
        user_id=user_id,
        title=title,
        fact_count=fact_count,
        created_at=created_at,
        last_active_at=last_active_at,
    )
