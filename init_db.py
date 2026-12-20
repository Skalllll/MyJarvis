"""Create jarvis.db with its tables.

Safe to run several times: existing tables and data are never touched (CREATE TABLE IF NOT EXISTS).

Usage:
    python init_db.py              # creates jarvis.db next to this file
    python init_db.py other.db     # creates another database (handy for tests)
"""
import sqlite3
import sys
from pathlib import Path

DEFAULT_DB_PATH = Path(__file__).parent / "jarvis.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL UNIQUE,
    goal        TEXT,
    status      TEXT NOT NULL DEFAULT 'active'
                CHECK (status IN ('active', 'paused', 'done')),
    next_step   TEXT,
    blocker     TEXT,
    updated_at  TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE TABLE IF NOT EXISTS tasks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    title       TEXT NOT NULL,
    project_id  INTEGER REFERENCES projects(id),
    due_date    TEXT,                       -- 'YYYY-MM-DD'
    priority    INTEGER NOT NULL DEFAULT 2 CHECK (priority IN (1, 2, 3)),
    status      TEXT NOT NULL DEFAULT 'todo'
                CHECK (status IN ('todo', 'in_progress', 'done')),
    created_at  TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    done_at     TEXT
);

CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    role        TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content     TEXT NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);
"""


def init_db(path=DEFAULT_DB_PATH):
    path = Path(path)
    existed = path.exists()
    with sqlite3.connect(path) as conn:
        conn.executescript(SCHEMA)
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name != 'sqlite_sequence' ORDER BY name")]
    conn.close()
    print(f"{'Updated' if existed else 'Created'} {path}")
    print("Tables:", ", ".join(tables))


if __name__ == "__main__":
    init_db(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DB_PATH)
