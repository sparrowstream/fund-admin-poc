"""Post balanced double-entry journal entries, and reverse them.

Amounts are whole numbers of the smallest currency unit (cents). 10000 is
100.00. Each line is either a debit or a credit, never both. An entry is
stored only when its debits add up to its credits. Nothing already stored
is changed: to undo an entry, post a reversal, which swaps every debit and
credit on a new entry.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from ledger.db import require_text, utc_now
from ledger.errors import UnbalancedEntry, UnknownEntry

_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True)
class JournalLine:
    """One debit or one credit against a single account."""

    account_id: int
    debit: int = 0
    credit: int = 0


def create_account(conn: sqlite3.Connection, name: str) -> int:
    """Add an account. The name cannot be changed later."""
    cleaned = require_text(name, "name")
    with conn:
        cursor = conn.execute(
            "INSERT INTO accounts (name, created_at) VALUES (?, ?)",
            (cleaned, utc_now()),
        )
    if cursor.lastrowid is None:
        raise RuntimeError("SQLite did not return an id for the new account.")
    return int(cursor.lastrowid)


def post_entry(
    conn: sqlite3.Connection,
    *,
    entry_date: str,
    description: str,
    made_by: str,
    lines: Sequence[JournalLine],
    reverses_entry_id: int | None = None,
) -> int:
    """Append one journal entry and its lines, or reject it if it does not balance.

    reverses_entry_id is set only when this entry undoes an earlier one.
    Use post_reversal for that. This function does not change the earlier entry.
    """
    parsed_date = _require_date(entry_date)
    parsed_description = require_text(description, "description")
    parsed_made_by = require_text(made_by, "made_by")
    parsed_lines = [_parse_line(line) for line in lines]
    debits = sum(line.debit for line in parsed_lines)
    credits = sum(line.credit for line in parsed_lines)
    if debits != credits:
        raise UnbalancedEntry(debits, credits)

    with conn:
        cursor = conn.execute(
            """
            INSERT INTO journal_entries (
                entry_date, description, made_by, recorded_at, reverses_entry_id
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (parsed_date, parsed_description, parsed_made_by, utc_now(), reverses_entry_id),
        )
        if cursor.lastrowid is None:
            raise RuntimeError("SQLite did not return an id for the new journal entry.")
        entry_id = int(cursor.lastrowid)
        conn.executemany(
            """
            INSERT INTO journal_lines (journal_entry_id, account_id, debit, credit)
            VALUES (?, ?, ?, ?)
            """,
            [
                (entry_id, line.account_id, line.debit, line.credit)
                for line in parsed_lines
            ],
        )
        stored_debits, stored_credits = conn.execute(
            """
            SELECT COALESCE(SUM(debit), 0), COALESCE(SUM(credit), 0)
            FROM journal_lines
            WHERE journal_entry_id = ?
            """,
            (entry_id,),
        ).fetchone()
        if int(stored_debits) != int(stored_credits):
            raise UnbalancedEntry(int(stored_debits), int(stored_credits))
    return entry_id


def post_reversal(
    conn: sqlite3.Connection,
    *,
    entry_id: int,
    entry_date: str,
    made_by: str,
    description: str | None = None,
) -> int:
    """Append a new entry that swaps the debits and credits of an existing one.

    The original entry stays as it was.
    """
    if isinstance(entry_id, bool) or not isinstance(entry_id, int):
        raise TypeError("entry_id must be an integer.")
    original = conn.execute(
        "SELECT id, description FROM journal_entries WHERE id = ?",
        (entry_id,),
    ).fetchone()
    if original is None:
        raise UnknownEntry(entry_id)

    stored_lines = conn.execute(
        """
        SELECT account_id, debit, credit
        FROM journal_lines
        WHERE journal_entry_id = ?
        ORDER BY id
        """,
        (entry_id,),
    ).fetchall()
    swapped = [
        JournalLine(account_id=row["account_id"], debit=row["credit"], credit=row["debit"])
        for row in stored_lines
    ]
    reversal_description = (
        require_text(description, "description")
        if description is not None
        else f"Reversal of entry {entry_id}: {original['description']}"
    )
    return post_entry(
        conn,
        entry_date=entry_date,
        description=reversal_description,
        made_by=made_by,
        lines=swapped,
        reverses_entry_id=entry_id,
    )


def _require_date(value: object) -> str:
    if not isinstance(value, str) or _DATE.fullmatch(value) is None:
        raise ValueError("entry_date must be a calendar date in YYYY-MM-DD form.")
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("entry_date must be a real calendar date.") from exc
    return value


def _parse_line(line: JournalLine) -> JournalLine:
    if not isinstance(line, JournalLine):
        raise TypeError("Each line must be a JournalLine.")
    account_id = _require_amount(line.account_id, "account_id")
    if account_id <= 0:
        raise ValueError("account_id must refer to an account.")
    debit = _require_amount(line.debit, "debit")
    credit = _require_amount(line.credit, "credit")
    if debit < 0 or credit < 0:
        raise ValueError("debit and credit cannot be negative.")
    if debit > 0 and credit > 0:
        raise ValueError("A line cannot have both a debit and a credit.")
    if debit == 0 and credit == 0:
        raise ValueError("A line must have either a debit or a credit.")
    return JournalLine(account_id=account_id, debit=debit, credit=credit)


def _require_amount(value: object, field: str) -> int:
    # bool is a subclass of int, and it is not a money amount.
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be a whole number of minor currency units.")
    return value
