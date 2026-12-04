"""SQLite store for saved reports.

Rules agreed with the client:
  * Reports are private to their author: every read and delete filters on
    `author_id`, so one user can never see or remove another user's reports.
  * Deletion is a HARD delete with no recovery window. `secure_delete` makes
    SQLite overwrite the freed pages, so deleted text does not linger in the file.
  * Every deletion is written to an audit table (ids, author, time) without
    any report content.

The store never decides *what* to delete: the agent resolves a candidate
list, a human confirms that exact list, and only those ids are removed.

A new connection per operation keeps the store safe to call from any thread.
In production this would be a managed database (e.g. Aurora/DynamoDB) with
the same interface.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    author_id   TEXT NOT NULL,
    thread_id   TEXT NOT NULL,
    title       TEXT NOT NULL,
    question    TEXT NOT NULL,
    content     TEXT NOT NULL,
    sql_json    TEXT NOT NULL DEFAULT '[]',
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_reports_author ON reports(author_id, created_at);
CREATE TABLE IF NOT EXISTS deletion_audit (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    author_id   TEXT NOT NULL,
    thread_id   TEXT NOT NULL,
    report_ids  TEXT NOT NULL,
    deleted     INTEGER NOT NULL,
    deleted_at  TEXT NOT NULL
);
"""

MAX_LIST = 100


@dataclass(frozen=True)
class Report:
    id: int
    author_id: str
    thread_id: str
    title: str
    question: str
    content: str
    sql: list[str]
    created_at: str

    def summary(self) -> dict:
        """What a confirmation prompt or listing shows (no full content)."""
        return {"id": self.id, "title": self.title, "created_at": self.created_at[:16].replace("T", " ")}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _like(text: str) -> str:
    escaped = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


class ReportStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA secure_delete = ON")
        try:
            with conn:  # commit or roll back
                yield conn
        finally:
            conn.close()

    @staticmethod
    def _row(r: sqlite3.Row) -> Report:
        return Report(
            id=r["id"], author_id=r["author_id"], thread_id=r["thread_id"], title=r["title"],
            question=r["question"], content=r["content"], sql=json.loads(r["sql_json"]),
            created_at=r["created_at"],
        )

    # -- write -------------------------------------------------------------
    def save(self, *, author_id: str, thread_id: str, title: str, question: str,
             content: str, sql: Sequence[str] = ()) -> int:
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO reports (author_id, thread_id, title, question, content, sql_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (author_id, thread_id, title.strip()[:200] or "Untitled report", question, content,
                 json.dumps(list(sql)), _now()),
            )
            return int(cur.lastrowid)

    def delete(self, ids: Sequence[int], *, author_id: str, thread_id: str) -> int:
        """Hard-delete exactly these ids, only if they belong to `author_id`.
        Returns how many rows were removed."""
        ids = sorted({int(i) for i in ids})
        if not ids:
            return 0
        marks = ",".join("?" * len(ids))
        with self._conn() as c:
            cur = c.execute(f"DELETE FROM reports WHERE author_id = ? AND id IN ({marks})", (author_id, *ids))
            deleted = cur.rowcount
            c.execute(
                "INSERT INTO deletion_audit (author_id, thread_id, report_ids, deleted, deleted_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (author_id, thread_id, json.dumps(ids), deleted, _now()),
            )
        return deleted

    # -- read --------------------------------------------------------------
    def get(self, report_id: int, *, author_id: str) -> Report | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM reports WHERE id = ? AND author_id = ?", (report_id, author_id)).fetchone()
        return self._row(r) if r else None

    def find(self, *, author_id: str, thread_id: str | None = None, text: str | None = None,
             ids: Sequence[int] | None = None, limit: int = MAX_LIST) -> list[Report]:
        """Reports of one author, newest first, optionally narrowed by
        conversation, by text mentioned in title/question/content, or by ids."""
        where, params = ["author_id = ?"], [author_id]
        if thread_id is not None:
            where.append("thread_id = ?")
            params.append(thread_id)
        if text:
            where.append("(title LIKE ? ESCAPE '\\' OR question LIKE ? ESCAPE '\\' OR content LIKE ? ESCAPE '\\')")
            params += [_like(text)] * 3
        if ids is not None:
            ids = [int(i) for i in ids]
            if not ids:
                return []
            where.append(f"id IN ({','.join('?' * len(ids))})")
            params += ids
        sql = f"SELECT * FROM reports WHERE {' AND '.join(where)} ORDER BY created_at DESC, id DESC LIMIT ?"
        with self._conn() as c:
            rows = c.execute(sql, (*params, limit)).fetchall()
        return [self._row(r) for r in rows]

    def audit(self, *, author_id: str) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM deletion_audit WHERE author_id = ? ORDER BY id", (author_id,)).fetchall()
        return [dict(r) for r in rows]
