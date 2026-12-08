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

# Legal structures the books can belong to. A cell is a PCC or ICC cell.
ENTITY_TYPES = (
    "fund",
    "cell",
    "side_pocket",
    "master",
    "feeder",
    "parallel_fund",
    "co_invest",
    "spv",
    "carry_vehicle",
)

# Tables that only ever grow. A trigger on each one blocks UPDATE and DELETE.
APPEND_ONLY_TABLES = (
    "entities",
    "accounts",
    "journal_entries",
    "journal_lines",
    "proof_of_work",
    "fund_settings",
    "exceptions",
    "chasers",
)

_ENTITY_TYPE_LIST = ", ".join(f"'{name}'" for name in ENTITY_TYPES)

SCHEMA_SQL = f"""
CREATE TABLE IF NOT EXISTS entities (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    type TEXT NOT NULL CHECK (type IN ({_ENTITY_TYPE_LIST})),
    parent_entity_id INTEGER REFERENCES entities(id),
    base_currency TEXT NOT NULL CHECK (base_currency GLOB '[A-Z][A-Z][A-Z]'),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS accounts (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    entity_id INTEGER NOT NULL REFERENCES entities(id),
    currency TEXT NOT NULL CHECK (currency GLOB '[A-Z][A-Z][A-Z]'),
    created_at TEXT NOT NULL,
    UNIQUE (entity_id, name)
);

CREATE TABLE IF NOT EXISTS journal_entries (
    id INTEGER PRIMARY KEY,
    entity_id INTEGER NOT NULL REFERENCES entities(id),
    entry_date TEXT NOT NULL,
    description TEXT NOT NULL,
    made_by TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    reverses_entry_id INTEGER REFERENCES journal_entries(id),
    link_id TEXT CHECK (link_id IS NULL OR length(link_id) > 0)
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

CREATE INDEX IF NOT EXISTS accounts_by_entity ON accounts(entity_id);
CREATE INDEX IF NOT EXISTS journal_entries_by_entity ON journal_entries(entity_id);
CREATE INDEX IF NOT EXISTS journal_entries_by_link ON journal_entries(link_id);
CREATE INDEX IF NOT EXISTS journal_lines_by_entry ON journal_lines(journal_entry_id);
CREATE INDEX IF NOT EXISTS journal_lines_by_account ON journal_lines(account_id);
CREATE INDEX IF NOT EXISTS proof_of_work_by_task ON proof_of_work(task_id);

CREATE TABLE IF NOT EXISTS fund_settings (
    id INTEGER PRIMARY KEY,
    entity_id INTEGER NOT NULL REFERENCES entities(id),
    setting_name TEXT NOT NULL,
    value TEXT NOT NULL,
    effective_date TEXT NOT NULL CHECK (
        effective_date GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'
    ),
    source_document_reference TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS fund_settings_by_entity
ON fund_settings(entity_id, setting_name, effective_date);

CREATE TABLE IF NOT EXISTS exceptions (
    id INTEGER PRIMARY KEY,
    exception_type TEXT NOT NULL CHECK (length(exception_type) > 0),
    entity_id INTEGER NOT NULL REFERENCES entities(id),
    investor_id TEXT CHECK (investor_id IS NULL OR length(investor_id) > 0),
    payment_ref TEXT CHECK (payment_ref IS NULL OR length(payment_ref) > 0),
    reason TEXT NOT NULL CHECK (length(reason) > 0),
    owner TEXT NOT NULL CHECK (owner IN ('operations', 'compliance', 'MLRO')),
    status TEXT NOT NULL CHECK (length(status) > 0),
    recorded_at TEXT NOT NULL,
    supersedes_id INTEGER REFERENCES exceptions(id)
);

CREATE INDEX IF NOT EXISTS exceptions_by_entity
ON exceptions(entity_id, payment_ref, id);

CREATE TABLE IF NOT EXISTS chasers (
    id INTEGER PRIMARY KEY,
    entity_id INTEGER NOT NULL REFERENCES entities(id),
    investor_id TEXT NOT NULL CHECK (length(investor_id) > 0),
    call_reference TEXT NOT NULL CHECK (length(call_reference) > 0),
    stage TEXT NOT NULL CHECK (stage IN ('first_reminder', 'second_reminder')),
    as_of_date TEXT NOT NULL CHECK (as_of_date GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'),
    letter_text TEXT NOT NULL CHECK (length(letter_text) > 0),
    ai_model TEXT NOT NULL CHECK (length(ai_model) > 0),
    recorded_at TEXT NOT NULL,
    UNIQUE (entity_id, investor_id, call_reference, stage)
);

CREATE TRIGGER IF NOT EXISTS journal_lines_same_entity
BEFORE INSERT ON journal_lines
BEGIN
    SELECT RAISE(ABORT, 'line account must belong to the entry entity')
    WHERE (
        SELECT entity_id FROM accounts WHERE id = NEW.account_id
    ) IS NOT (
        SELECT entity_id FROM journal_entries WHERE id = NEW.journal_entry_id
    );
END;

CREATE TRIGGER IF NOT EXISTS journal_lines_same_currency
BEFORE INSERT ON journal_lines
BEGIN
    SELECT RAISE(ABORT, 'line currency must match the other lines on the entry')
    WHERE EXISTS (
        SELECT 1
        FROM journal_lines AS existing
        JOIN accounts AS existing_account ON existing_account.id = existing.account_id
        JOIN accounts AS new_account ON new_account.id = NEW.account_id
        WHERE existing.journal_entry_id = NEW.journal_entry_id
          AND existing_account.currency != new_account.currency
    );
END;

CREATE TRIGGER IF NOT EXISTS journal_entries_link_is_a_pair
BEFORE INSERT ON journal_entries
WHEN NEW.link_id IS NOT NULL
BEGIN
    SELECT RAISE(ABORT, 'a link id can belong to only two entries')
    WHERE (
        SELECT COUNT(*) FROM journal_entries WHERE link_id = NEW.link_id
    ) >= 2;
END;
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


def require_id(value: object, field: str) -> int:
    """Return a positive integer id."""
    # bool is a subclass of int, and it is not an id.
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an integer.")
    if value <= 0:
        raise ValueError(f"{field} must be a positive integer.")
    return value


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
    conn.execute("PRAGMA foreign_keys = ON")
    return conn
