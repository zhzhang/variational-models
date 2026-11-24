"""SQLite store for graded attempts and solution reveals."""
from __future__ import annotations

import json
import os
import pathlib
import sqlite3
import threading
import time

DEFAULT_DB = pathlib.Path.home() / ".varcourse" / "progress.sqlite"

SCHEMA = """
CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    exercise_id TEXT NOT NULL,
    answer TEXT NOT NULL,
    verdict TEXT NOT NULL,
    score REAL NOT NULL,
    feedback TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS attempts_ex ON attempts(exercise_id);
CREATE TABLE IF NOT EXISTS reveals (
    exercise_id TEXT PRIMARY KEY,
    revealed_at REAL NOT NULL
);
"""


class Store:
    def __init__(self, path: str | os.PathLike | None = None):
        self.path = str(path or os.environ.get("VARCOURSE_DB", DEFAULT_DB))
        if self.path != ":memory:":
            pathlib.Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(SCHEMA)

    def add_attempt(self, exercise_id: str, answer: str, result: dict) -> int:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO attempts (exercise_id, answer, verdict, score, feedback, created_at) VALUES (?,?,?,?,?,?)",
                (exercise_id, answer, result["verdict"], result["score"], json.dumps(result), time.time()),
            )
            return cur.lastrowid

    def attempts(self, exercise_id: str, limit: int = 20) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM attempts WHERE exercise_id = ? ORDER BY id DESC LIMIT ?", (exercise_id, limit)
            ).fetchall()
        return [{"id": r["id"], "answer": r["answer"], "created_at": r["created_at"],
                 "result": json.loads(r["feedback"])} for r in rows]

    def mark_revealed(self, exercise_id: str):
        with self._lock, self._conn:
            self._conn.execute("INSERT OR IGNORE INTO reveals VALUES (?, ?)", (exercise_id, time.time()))

    def progress(self) -> dict[str, dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT exercise_id, MAX(score) AS best, COUNT(*) AS n FROM attempts GROUP BY exercise_id"
            ).fetchall()
            revealed = {r[0] for r in self._conn.execute("SELECT exercise_id FROM reveals")}
        out = {r["exercise_id"]: {"best": r["best"], "attempts": r["n"], "revealed": r["exercise_id"] in revealed}
               for r in rows}
        for ex in revealed - out.keys():
            out[ex] = {"best": None, "attempts": 0, "revealed": True}
        return out
