"""Persistent fetch checkpoints and conservative daily request reservations."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path


DEFAULT_DAILY_LIMITS = {"api_football": 80}
RETRYABLE = {"pending", "partial", "failed"}
FINISH_STATES = {"complete", "partial", "unavailable", "failed"}


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class FetchQueue:
    def __init__(self, path: Path, daily_limits: dict[str, int] | None = None):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.daily_limits = daily_limits or DEFAULT_DAILY_LIMITS
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS jobs (
                    id INTEGER PRIMARY KEY,
                    provider TEXT NOT NULL,
                    entity_type TEXT NOT NULL,
                    entity_id TEXT NOT NULL,
                    season TEXT NOT NULL DEFAULT '',
                    page INTEGER NOT NULL DEFAULT 1,
                    url TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    retry_at TEXT,
                    started_at TEXT,
                    finished_at TEXT,
                    raw_ref TEXT,
                    error TEXT,
                    UNIQUE (provider, entity_type, entity_id, season, page)
                );
                CREATE TABLE IF NOT EXISTS daily_usage (
                    provider TEXT NOT NULL,
                    day_utc TEXT NOT NULL,
                    reserved INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (provider, day_utc)
                );
            """)

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def enqueue(self, provider: str, entity_type: str, entity_id: str,
                url: str, season: str = "", page: int = 1) -> int:
        if not provider or not entity_type or not entity_id or not url or page < 1:
            raise ValueError("invalid queue key or URL")
        with self._connect() as db:
            db.execute("""INSERT OR IGNORE INTO jobs
                (provider, entity_type, entity_id, season, page, url)
                VALUES (?, ?, ?, ?, ?, ?)""",
                (provider, entity_type, entity_id, season, page, url))
            row = db.execute("""SELECT id FROM jobs WHERE provider=? AND entity_type=?
                AND entity_id=? AND season=? AND page=?""",
                (provider, entity_type, entity_id, season, page)).fetchone()
            return int(row["id"])

    def claim(self, provider: str, daily_limit: int | None = None) -> dict | None:
        limit = daily_limit if daily_limit is not None else self.daily_limits.get(provider, 0)
        if limit <= 0:
            return None
        now = utc_now()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""INSERT OR IGNORE INTO daily_usage (provider, day_utc)
                VALUES (?, ?)""", (provider, now.date().isoformat()))
            usage = db.execute("""SELECT reserved FROM daily_usage
                WHERE provider=? AND day_utc=?""", (provider, now.date().isoformat())).fetchone()
            if usage["reserved"] >= limit:
                return None
            row = db.execute("""SELECT * FROM jobs WHERE provider=?
                AND status IN ('pending','partial','failed')
                AND attempts<3
                AND (retry_at IS NULL OR retry_at<=?)
                ORDER BY id LIMIT 1""", (provider, now.isoformat())).fetchone()
            if row is None:
                return None
            db.execute("""UPDATE jobs SET status='in_progress', attempts=attempts+1,
                started_at=?, error=NULL WHERE id=?""", (now.isoformat(), row["id"]))
            db.execute("""UPDATE daily_usage SET reserved=reserved+1
                WHERE provider=? AND day_utc=?""", (provider, now.date().isoformat()))
            return dict(row) | {"status": "in_progress", "attempts": row["attempts"] + 1}

    def finish(self, job_id: int, status: str, raw_ref: str | None = None,
               error: str | None = None, retry_after_seconds: int | None = None) -> None:
        if status not in FINISH_STATES:
            raise ValueError(f"invalid finish status: {status}")
        now = utc_now()
        retry_at = (now + timedelta(seconds=retry_after_seconds)).isoformat() \
            if retry_after_seconds is not None and status in {"partial", "failed"} else None
        with self._connect() as db:
            result = db.execute("""UPDATE jobs SET status=?, raw_ref=?, error=?,
                retry_at=?, finished_at=? WHERE id=? AND status='in_progress'""",
                (status, raw_ref, error, retry_at, now.isoformat(), job_id))
            if result.rowcount != 1:
                raise ValueError(f"job {job_id} is not in_progress")

    def recover_stale(self, older_than_seconds: int = 3600) -> int:
        cutoff = (utc_now() - timedelta(seconds=older_than_seconds)).isoformat()
        with self._connect() as db:
            result = db.execute("""UPDATE jobs SET status='pending',
                error='recovered after interrupted worker' WHERE status='in_progress'
                AND started_at<?""", (cutoff,))
            return result.rowcount

    def status(self) -> dict:
        with self._connect() as db:
            jobs = {row["status"]: row["n"] for row in db.execute(
                "SELECT status, COUNT(*) AS n FROM jobs GROUP BY status")}
            usage = [dict(row) for row in db.execute(
                "SELECT provider, day_utc, reserved FROM daily_usage ORDER BY day_utc,provider")]
        return {"jobs": jobs, "daily_usage": usage}
