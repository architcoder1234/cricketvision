"""SQLite failure-analysis log for CricketVision."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_DB_PATH = Path(__file__).resolve().parent / "data" / "failure_analysis.sqlite3"
FAILURE_CATEGORIES = (
    "Incorrect identification",
    "False match",
    "Unknown person not rejected",
    "Face not detected",
    "Difficult image conditions",
)


def _connect(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS failures (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_name TEXT NOT NULL,
            category TEXT NOT NULL,
            expected_label TEXT NOT NULL,
            predicted_label TEXT NOT NULL,
            similarity REAL,
            notes TEXT,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def log_failure(
    image_name: str,
    category: str,
    expected_label: str,
    predicted_label: str,
    similarity: float | None = None,
    notes: str = "",
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    if category not in FAILURE_CATEGORIES:
        raise ValueError(f"category must be one of {FAILURE_CATEGORIES}")
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with closing(_connect(db_path)) as conn:
        cur = conn.execute(
            """
            INSERT INTO failures (image_name, category, expected_label, predicted_label, similarity, notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (image_name.strip(), category, expected_label.strip(), predicted_label.strip(), similarity, notes.strip(), timestamp),
        )
        conn.commit()
        return int(cur.lastrowid)


def load_failures(limit: int = 30, db_path: Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    with closing(_connect(db_path)) as conn:
        rows = conn.execute("SELECT * FROM failures ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(row) for row in rows]


def failure_summary(db_path: Path = DEFAULT_DB_PATH) -> dict[str, int]:
    counts = {cat: 0 for cat in FAILURE_CATEGORIES}
    counts["total"] = 0
    with closing(_connect(db_path)) as conn:
        rows = conn.execute("SELECT category, COUNT(*) AS cnt FROM failures GROUP BY category").fetchall()
    for row in rows:
        if row["category"] in counts:
            counts[row["category"]] = int(row["cnt"])
            counts["total"] += int(row["cnt"])
    return counts
