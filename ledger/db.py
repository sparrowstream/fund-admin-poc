"""Open the SQLite ledger and create its append-only tables.

The database file is data/fund.db. Inserts are allowed. Updates and deletes
are rejected by triggers, so a mistake has to be fixed with a new entry.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "fund.db"

# Tables that only ever grow. A trigger on each one blocks UPDATE and DELETE.
APPEND_ONLY_TABLES = (
    "accounts",
    "journal_entries",
    "journal_lines",
    "proof_of_work",
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS accounts (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS journal_entries (
    id INTEGER PRIMARY KEY,
    entry_date TEXT NOT NULL,
    description TEXT NOT NULL,
    made_by TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    reverses_entry_id INTEGER REFERENCES journal_entries(id)
);

CREATE TABLE IF NOT EXISTS journal_lines (
    id INTEGER PRIMARY KEY,
    journal_entry_id INTEGER NOT NULL REFERENCES journal_entries(id),
    account_id INTEGER NOT NULL REFERENCES accounts(id),
    debit INTEGER NOT NULL CHECK (debit >= 0),
    credit INTEGER NOT NULL CHECK (credit >= 0),
    CHECK (debit > 0 OR credit > 0),
    CHECK (debit = 0 OR credit = 0)
);

CREATE TABLE IF NOT EXISTS proof_of_work (
    id INTEGER PRIMARY KEY,
    task_id TEXT NOT NULL,
    agent_name TEXT NOT NULL,
    task_type TEXT NOT NULL,
    inputs TEXT NOT NULL,
    checks_run TEXT NOT NULL,
    result TEXT NOT NULL,
    ai_model TEXT NOT NULL,
    approver TEXT NOT NULL,
    timestamp TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS journal_lines_by_entry
    ON journal_lines(journal_entry_id);
CREATE INDEX IF NOT EXISTS journal_lines_by_account
    ON journal_lines(account_id);
CREATE INDEX IF NOT EXISTS proof_of_work_by_task
    ON proof_of_work(task_id);
"""


def utc_now() -> str:
    """Current UTC time as text, stored with each new row."""
    return datetime.now(timezone.utc).isoformat()


def require_text(value: object, field: str) -> str:
    """Return stripped text, or raise if the value is missing."""
    if not isinstance(value, str):
        raise TypeError(f"{field} must be text.")
    text = value.strip()
    if not text:
        raise ValueError(f"{field} is required.")
    return text


def _append_only_sql(table: str) -> str:
    return f"""
CREATE TRIGGER IF NOT EXISTS {table}_block_update
BEFORE UPDATE ON {table}
BEGIN
    SELECT RAISE(ABORT, 'append-only: {table} cannot be updated');
END;

CREATE TRIGGER IF NOT EXISTS {table}_block_delete
BEFORE DELETE ON {table}
BEGIN
    SELECT RAISE(ABORT, 'append-only: {table} cannot be deleted');
END;
"""


def init_schema(conn: sqlite3.Connection) -> None:
    """Create tables and append-only triggers if they are not already there."""
    conn.executescript(SCHEMA_SQL)
    conn.executescript("".join(_append_only_sql(table) for table in APPEND_ONLY_TABLES))


def connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Open the ledger database, creating data/fund.db on first use.

    Pass db_path to open a different file (the tests do this).
    """
    path = DEFAULT_DB_PATH if db_path is None else Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    init_schema(conn)
    return conn
