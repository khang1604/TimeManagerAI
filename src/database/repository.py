"""SQLite repository for storing confirmed student schedules and candidate shifts."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

from src.perception.schemas import ScheduleEvent

DEFAULT_DB_PATH = Path("data/local/timemanager.db")


class ScheduleRepository:
    """Lightweight SQLite repository enforcing explicit confirmation before persistence."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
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
            )

    def save_confirmed_events(self, events: list[ScheduleEvent]) -> int:
        """Persist only confirmed events into SQLite; return saved count."""
        saved = 0
        with self._connect() as conn:
            for ev in events:
                if ev.status != "confirmed":
                    continue
                conn.execute(
                    """
                    INSERT OR REPLACE INTO schedule_events (
                        event_id, student_id, title, event_type, start_at, end_at,
                        difficulty, location_id, is_fixed, priority, source, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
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
                saved += 1
        return saved

    def list_student_events(self, student_id: str) -> list[ScheduleEvent]:
        """Load all saved events for a student ordered by start_at."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT event_id, student_id, title, event_type, start_at, end_at,
                       difficulty, location_id, is_fixed, priority, source, status
                FROM schedule_events
                WHERE student_id = ?
                ORDER BY start_at ASC
                """,
                (student_id,),
            ).fetchall()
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
