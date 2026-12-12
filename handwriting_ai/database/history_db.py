"""SQLite recognition history."""
from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from handwriting_ai.config import PATHS

_SCHEMA = """
CREATE TABLE IF NOT EXISTS recognitions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    image_path TEXT,
    mode TEXT NOT NULL,
    recognized_text TEXT NOT NULL,
    corrected_text TEXT,
    confidence REAL,
    quality_score INTEGER,
    num_lines INTEGER,
    model_name TEXT,
    elapsed_ms REAL
);
CREATE INDEX IF NOT EXISTS idx_rec_created ON recognitions(created_at);
"""


@dataclass
class HistoryRecord:
    id: int
    created_at: str
    image_path: str
    mode: str
    recognized_text: str
    corrected_text: str | None
    confidence: float
    quality_score: int
    num_lines: int
    model_name: str
    elapsed_ms: float

    @property
    def final_text(self) -> str:
        """The user's correction if there is one, else the model output."""
        return self.corrected_text if self.corrected_text is not None else self.recognized_text


class HistoryDB:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else PATHS.db_path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(_SCHEMA)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def add(self, *, image_path: str, mode: str, text: str, confidence: float, quality_score: int = 0,
            num_lines: int = 1, model_name: str = "", elapsed_ms: float = 0.0) -> int:
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO recognitions (created_at,image_path,mode,recognized_text,confidence,quality_score,"
                "num_lines,model_name,elapsed_ms) VALUES (?,?,?,?,?,?,?,?,?)",
                (time.strftime("%Y-%m-%d %H:%M:%S"), image_path, mode, text, float(confidence), int(quality_score),
                 int(num_lines), model_name, float(elapsed_ms)))
            return int(cur.lastrowid)

    @staticmethod
    def _rec(row: sqlite3.Row) -> HistoryRecord:
        return HistoryRecord(row["id"], row["created_at"], row["image_path"] or "", row["mode"],
                             row["recognized_text"], row["corrected_text"], row["confidence"] or 0.0,
                             row["quality_score"] or 0, row["num_lines"] or 0, row["model_name"] or "",
                             row["elapsed_ms"] or 0.0)

    def get(self, rec_id: int) -> HistoryRecord | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM recognitions WHERE id=?", (rec_id,)).fetchone()
        return self._rec(row) if row else None

    def list(self, search: str = "", limit: int = 200, offset: int = 0) -> list[HistoryRecord]:
        q = "SELECT * FROM recognitions"
        args: list = []
        if search:
            q += " WHERE recognized_text LIKE ? OR corrected_text LIKE ? OR image_path LIKE ?"
            args += [f"%{search}%"] * 3
        q += " ORDER BY id DESC LIMIT ? OFFSET ?"
        args += [limit, offset]
        with self._conn() as c:
            return [self._rec(r) for r in c.execute(q, args).fetchall()]

    def update_correction(self, rec_id: int, corrected_text: str) -> bool:
        with self._conn() as c:
            return c.execute("UPDATE recognitions SET corrected_text=? WHERE id=?",
                             (corrected_text, rec_id)).rowcount > 0

    def delete(self, rec_id: int) -> bool:
        with self._conn() as c:
            return c.execute("DELETE FROM recognitions WHERE id=?", (rec_id,)).rowcount > 0

    def clear(self) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM recognitions")

    def stats(self) -> dict:
        with self._conn() as c:
            r = c.execute("SELECT COUNT(*) n, AVG(confidence) conf, SUM(corrected_text IS NOT NULL) corr "
                          "FROM recognitions").fetchone()
        return {"total": int(r["n"] or 0), "avg_confidence": float(r["conf"] or 0.0), "corrected": int(r["corr"] or 0)}

    def to_dataframe(self) -> pd.DataFrame:
        with self._conn() as c:
            return pd.read_sql_query("SELECT * FROM recognitions ORDER BY id DESC", c)

    def export_csv(self, path: str | Path) -> Path:
        path = Path(path)
        self.to_dataframe().to_csv(path, index=False, encoding="utf-8-sig")
        return path
