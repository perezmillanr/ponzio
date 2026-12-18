# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Persistent cross-session memory service and async background consolidation."""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.memory.base_memory_service import (
    BaseMemoryService,
    SearchMemoryResponse,
)
from google.adk.memory.memory_entry import MemoryEntry
from google.adk.sessions.session import Session
from google.genai import types
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.app_utils.observability import (
    PiiRedactor,
    get_pii_redactor,
    get_structured_logger,
)
from app.config import get_cloud_sql_postgres_uri, get_config

logger = get_structured_logger(__name__)

_PREFERENCE_HINTS = (
    "prefer",
    "always",
    "never",
    "protect",
    "formation",
    "4-3-1-2",
    "4-2-3-1",
    "4-3-3",
    "3-5-2",
    "4-4-2",
    "yellow",
    "copa",
    "reserva",
    "press",
    "ponzio",
)

_BACKGROUND_TASKS: set[asyncio.Task[Any]] = set()


def _extract_durable_facts(session: Session, redactor: PiiRedactor) -> list[str]:
    """Extract and PII-scrub durable tactical preferences from session events."""
    facts: list[str] = []
    seen: set[str] = set()

    for event in session.events:
        if not event.content or not event.content.parts:
            continue
        author = event.author or event.content.role or "user"
        if author != "user":
            continue
        for part in event.content.parts:
            text = (part.text or "").strip()
            if not text:
                continue
            lowered = text.lower()
            if any(hint in lowered for hint in _PREFERENCE_HINTS):
                scrubbed = redactor.redact_text(text)
                normalized = re.sub(r"\s+", " ", scrubbed)[:500]
                if normalized and normalized not in seen:
                    seen.add(normalized)
                    facts.append(normalized)
    return facts


class PersistentMemoryService(BaseMemoryService):
    """SQLite-backed ADK memory service with PII scrubbing before persistence.

    Used for local development, demos, and tests; Cloud Run deployments with
    ``MEMORY_SERVICE_URI=agentengine://...`` can swap to VertexAiMemoryBankService.
    """

    def __init__(
        self,
        db_path: Path | None = None,
        redactor: PiiRedactor | None = None,
    ) -> None:
        self._db_path = db_path or (get_config().local_data_dir / "river_memory.db")
        self._redactor = redactor or get_pii_redactor()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tactical_memories (
                    memory_id TEXT PRIMARY KEY,
                    app_name TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    fact_text TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(app_name, user_id, fact_text)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS confirmed_lineups (
                    submission_id TEXT PRIMARY KEY,
                    opponent_slug TEXT NOT NULL,
                    formation TEXT NOT NULL,
                    starters_json TEXT NOT NULL,
                    bench_json TEXT NOT NULL,
                    tactical_plan_summary TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def _save_facts_sync(self, app_name: str, user_id: str, facts: list[str]) -> int:
        if not facts:
            return 0
        now = datetime.now(UTC).isoformat()
        inserted = 0
        with self._connect() as conn:
            for fact in facts:
                cursor = conn.execute(
                    """
                    INSERT OR IGNORE INTO tactical_memories
                        (memory_id, app_name, user_id, fact_text, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (str(uuid.uuid4()), app_name, user_id, fact, now),
                )
                inserted += cursor.rowcount
        return inserted

    def _search_sync(
        self, app_name: str, user_id: str, query: str, limit: int = 8
    ) -> list[MemoryEntry]:
        tokens = [t for t in re.findall(r"[a-z0-9-]+", query.lower()) if len(t) > 2]
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT memory_id, fact_text, created_at
                FROM tactical_memories
                WHERE app_name = ? AND user_id = ?
                ORDER BY created_at DESC
                LIMIT 50
                """,
                (app_name, user_id),
            ).fetchall()

        scored: list[tuple[int, sqlite3.Row]] = []
        for row in rows:
            text_lower = row["fact_text"].lower()
            overlap = sum(1 for tok in tokens if tok in text_lower)
            if not tokens or overlap > 0:
                scored.append((overlap, row))

        # Fall back to most recent preferences when query tokens are general.
        if not scored and rows:
            scored = [(0, row) for row in rows[:limit]]

        scored.sort(key=lambda item: item[0], reverse=True)
        entries: list[MemoryEntry] = []
        for _, row in scored[:limit]:
            entries.append(
                MemoryEntry(
                    id=row["memory_id"],
                    author="user",
                    timestamp=row["created_at"],
                    content=types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=row["fact_text"])],
                    ),
                    custom_metadata={"source": "river_persistent_memory"},
                )
            )
        return entries

    async def add_session_to_memory(self, session: Session) -> None:
        """Extract, scrub PII, and persist tactical preferences from a session."""
        facts = _extract_durable_facts(session, self._redactor)
        if not facts:
            return
        inserted = await asyncio.to_thread(
            self._save_facts_sync, session.app_name, session.user_id, facts
        )
        logger.info(
            "Consolidated tactical memories asynchronously",
            extra={
                "event_type": "async_memory_consolidated",
                "user_id": session.user_id,
                "extracted_count": len(facts),
                "inserted_count": inserted,
            },
        )

    async def search_memory(
        self, *, app_name: str, user_id: str, query: str
    ) -> SearchMemoryResponse:
        """Retrieve relevant persisted tactical preferences for a user."""
        memories = await asyncio.to_thread(self._search_sync, app_name, user_id, query)
        return SearchMemoryResponse(memories=memories)

    async def _insert_confirmed_lineup_postgres(
        self,
        postgres_uri: str,
        *,
        submission_id: str,
        opponent_slug: str,
        formation: str,
        starters_json: str,
        bench_json: str,
        safe_summary: str,
        created_at: str,
    ) -> None:
        engine = create_async_engine(postgres_uri)
        try:
            async with engine.begin() as conn:
                await conn.execute(
                    text(
                        """
                        CREATE TABLE IF NOT EXISTS confirmed_lineups (
                            submission_id TEXT PRIMARY KEY,
                            opponent_slug TEXT NOT NULL,
                            formation TEXT NOT NULL,
                            starters_json TEXT NOT NULL,
                            bench_json TEXT NOT NULL,
                            tactical_plan_summary TEXT NOT NULL,
                            created_at TEXT NOT NULL
                        )
                        """
                    )
                )
                await conn.execute(
                    text(
                        """
                        INSERT INTO confirmed_lineups (
                            submission_id,
                            opponent_slug,
                            formation,
                            starters_json,
                            bench_json,
                            tactical_plan_summary,
                            created_at
                        )
                        VALUES (
                            :submission_id,
                            :opponent_slug,
                            :formation,
                            :starters_json,
                            :bench_json,
                            :tactical_plan_summary,
                            :created_at
                        )
                        """
                    ),
                    {
                        "submission_id": submission_id,
                        "opponent_slug": opponent_slug,
                        "formation": formation,
                        "starters_json": starters_json,
                        "bench_json": bench_json,
                        "tactical_plan_summary": safe_summary,
                        "created_at": created_at,
                    },
                )
        finally:
            await engine.dispose()

    def record_confirmed_lineup(
        self,
        *,
        opponent_slug: str,
        formation: str,
        starters: list[str],
        bench: list[str],
        tactical_plan_summary: str,
    ) -> str:
        """Persist a Ponzio-confirmed Starting XI sheet to Cloud SQL or local SQLite."""
        submission_id = f"XI-{uuid.uuid4().hex[:8].upper()}"
        safe_summary = self._redactor.redact_text(tactical_plan_summary)
        starters_json = json.dumps(starters)
        bench_json = json.dumps(bench)
        now = datetime.now(UTC).isoformat()

        postgres_uri = get_cloud_sql_postgres_uri()
        if postgres_uri:
            coro = self._insert_confirmed_lineup_postgres(
                postgres_uri,
                submission_id=submission_id,
                opponent_slug=opponent_slug,
                formation=formation,
                starters_json=starters_json,
                bench_json=bench_json,
                safe_summary=safe_summary,
                created_at=now,
            )
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                asyncio.run(coro)
            else:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    pool.submit(asyncio.run, coro).result()
            return submission_id

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO confirmed_lineups (
                    submission_id,
                    opponent_slug,
                    formation,
                    starters_json,
                    bench_json,
                    tactical_plan_summary,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    submission_id,
                    opponent_slug,
                    formation,
                    starters_json,
                    bench_json,
                    safe_summary,
                    now,
                ),
            )
        return submission_id

    def list_confirmed_lineups(self, limit: int = 10) -> list[dict[str, Any]]:
        """List recently confirmed matchday XI submissions."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT submission_id, opponent_slug, formation, starters_json,
                       bench_json, tactical_plan_summary, created_at
                FROM confirmed_lineups
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "submission_id": row["submission_id"],
                "opponent_slug": row["opponent_slug"],
                "formation": row["formation"],
                "starters": json.loads(row["starters_json"]),
                "bench": json.loads(row["bench_json"]),
                "tactical_plan_summary": row["tactical_plan_summary"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]


async def _consolidate_memory_in_background(callback_context: CallbackContext) -> None:
    """Run memory consolidation off the critical response path."""
    try:
        if callback_context._invocation_context.memory_service is None:
            return
        await callback_context.add_session_to_memory()
    except Exception as exc:
        logger.warning(
            "Background memory consolidation failed: %s",
            exc,
            extra={"event_type": "async_memory_error"},
        )


def _track_background_task(task: asyncio.Task[Any]) -> None:
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)


async def flush_pending_memory_tasks() -> None:
    """Await any pending async memory consolidation tasks (used in tests/shutdown)."""
    if not _BACKGROUND_TASKS:
        return
    await asyncio.gather(*list(_BACKGROUND_TASKS), return_exceptions=True)


async def schedule_async_memory_consolidation(
    callback_context: CallbackContext,
) -> None:
    """Non-blocking after_agent_callback that schedules background memory extraction."""
    if callback_context._invocation_context.memory_service is None:
        return None
    task = asyncio.create_task(_consolidate_memory_in_background(callback_context))
    _track_background_task(task)
    return None
