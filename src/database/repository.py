"""Persistence repository supporting Neon Postgres (via DATABASE_URL) and local SQLite."""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from src.perception.schemas import ScheduleEvent

DEFAULT_DB_PATH = Path("data/local/timemanager.db")


class ScheduleRepository:
    """Repository persisting confirmed events to Neon Postgres (if DATABASE_URL is set) or SQLite."""

    def __init__(
        self,
        db_path: str | Path = DEFAULT_DB_PATH,
        database_url: str | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.database_url = database_url if database_url is not None else os.getenv("DATABASE_URL", "").strip()
        if not self.database_url:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect_pg(self) -> Any:
        import psycopg2

        return psycopg2.connect(self.database_url, connect_timeout=5)

    def _connect_sqlite(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_schema(self) -> None:
        ddl = """
        CREATE TABLE IF NOT EXISTS schedule_events (
            event_id TEXT PRIMARY KEY,
            student_id TEXT NOT NULL,
            title TEXT NOT NULL,
            event_type TEXT NOT NULL,
            start_at TEXT NOT NULL,
            end_at TEXT NOT NULL,
            difficulty INTEGER,
            location_id TEXT,
            is_fixed INTEGER NOT NULL,
            priority INTEGER NOT NULL,
            source TEXT NOT NULL,
            status TEXT NOT NULL
        )
        """
        if self.database_url:
            with self._connect_pg() as conn:
                with conn.cursor() as cur:
                    cur.execute(ddl)
                conn.commit()
        else:
            with self._connect_sqlite() as conn:
                conn.execute(ddl)

    def save_confirmed_events(self, events: list[ScheduleEvent]) -> int:
        """Persist only confirmed events into Neon Postgres or SQLite; return saved count."""
        confirmed = [ev for ev in events if ev.status == "confirmed"]
        if not confirmed:
            return 0

        if self.database_url:
            sql = """
            INSERT INTO schedule_events (
                event_id, student_id, title, event_type, start_at, end_at,
                difficulty, location_id, is_fixed, priority, source, status
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (event_id) DO UPDATE SET
                student_id = EXCLUDED.student_id,
                title = EXCLUDED.title,
                event_type = EXCLUDED.event_type,
                start_at = EXCLUDED.start_at,
                end_at = EXCLUDED.end_at,
                difficulty = EXCLUDED.difficulty,
                location_id = EXCLUDED.location_id,
                is_fixed = EXCLUDED.is_fixed,
                priority = EXCLUDED.priority,
                source = EXCLUDED.source,
                status = EXCLUDED.status
            """
            with self._connect_pg() as conn:
                with conn.cursor() as cur:
                    for ev in confirmed:
                        cur.execute(
                            sql,
                            (
                                ev.event_id,
                                ev.student_id,
                                ev.title,
                                ev.event_type,
                                ev.start_at.isoformat(),
                                ev.end_at.isoformat(),
                                ev.difficulty,
                                ev.location_id,
                                int(ev.is_fixed),
                                ev.priority,
                                ev.source,
                                ev.status,
                            ),
                        )
                conn.commit()
            return len(confirmed)

        sql_sqlite = """
        INSERT OR REPLACE INTO schedule_events (
            event_id, student_id, title, event_type, start_at, end_at,
            difficulty, location_id, is_fixed, priority, source, status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        with self._connect_sqlite() as conn:
            for ev in confirmed:
                conn.execute(
                    sql_sqlite,
                    (
                        ev.event_id,
                        ev.student_id,
                        ev.title,
                        ev.event_type,
                        ev.start_at.isoformat(),
                        ev.end_at.isoformat(),
                        ev.difficulty,
                        ev.location_id,
                        int(ev.is_fixed),
                        ev.priority,
                        ev.source,
                        ev.status,
                    ),
                )
        return len(confirmed)

    def list_student_events(self, student_id: str) -> list[ScheduleEvent]:
        """Load all saved events for a student ordered by start_at."""
        query = """
        SELECT event_id, student_id, title, event_type, start_at, end_at,
               difficulty, location_id, is_fixed, priority, source, status
        FROM schedule_events
        WHERE student_id = {ph}
        ORDER BY start_at ASC
        LIMIT 100
        """
        if self.database_url:
            with self._connect_pg() as conn:
                with conn.cursor() as cur:
                    cur.execute(query.format(ph="%s"), (student_id,))
                    rows = cur.fetchall()
        else:
            with self._connect_sqlite() as conn:
                rows = conn.execute(query.format(ph="?"), (student_id,)).fetchall()

        return [
            ScheduleEvent(
                event_id=r[0],
                student_id=r[1],
                title=r[2],
                event_type=r[3],
                start_at=datetime.fromisoformat(r[4]),
                end_at=datetime.fromisoformat(r[5]),
                difficulty=r[6],
                location_id=r[7],
                is_fixed=bool(r[8]),
                priority=r[9],
                source=r[10],
                status=r[11],
            )
            for r in rows
        ]
