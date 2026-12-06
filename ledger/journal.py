"""Post balanced double-entry journal entries, and reverse them.

Amounts are whole numbers of the smallest currency unit (cents). 10000 is
100.00. Each line is either a debit or a credit, never both. An entry
belongs to one entity. Every line must use an account of that entity, and
every account on the entry must use the same currency. An entry is stored
only when its debits add up to its credits.

Money moving between two entities is two entries, one in each set of books,
posted together with a shared link id. The amounts match and the currency
is the same. Nothing already stored is changed: to undo an entry, post a
reversal. Undoing one side of a linked pair also reverses the other side.
"""

from __future__ import annotations

import re
import sqlite3
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from ledger.db import require_id, require_text, utc_now
from ledger.entities import require_currency
from ledger.errors import (
    ForeignEntityLine,
    LedgerError,
    LinkedEntryMismatch,
    MixedCurrency,
    UnbalancedEntry,
    UnknownAccount,
    UnknownEntity,
    UnknownEntry,
)

_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True)
class JournalLine:
    """One debit or one credit against a single account."""

    account_id: int
    debit: int = 0
    credit: int = 0


@dataclass(frozen=True)
class JournalEntryDraft:
    """One side of an inter-entity posting, before it is stored."""

    entity_id: int
    entry_date: str
    description: str
    made_by: str
    lines: tuple[JournalLine, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "lines", tuple(self.lines))


@dataclass(frozen=True)
class _PreparedEntry:
    entity_id: int
    entry_date: str
    description: str
    made_by: str
    lines: tuple[JournalLine, ...]
    currency: str
    amount: int
    reverses_entry_id: int | None


def create_account(
    conn: sqlite3.Connection,
    name: str,
    *,
    entity_id: int,
    currency: str,
) -> int:
    """Add an account on one entity. The name and currency stay as stored."""
    cleaned = require_text(name, "name")
    owner_id = _existing_entity(conn, entity_id)
    code = require_currency(currency, "currency")
    with conn:
        cursor = conn.execute(
            """
            INSERT INTO accounts (name, entity_id, currency, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (cleaned, owner_id, code, utc_now()),
        )
    if cursor.lastrowid is None:
        raise RuntimeError("SQLite did not return an id for the new account.")
    return int(cursor.lastrowid)


def post_entry(
    conn: sqlite3.Connection,
    *,
    entity_id: int,
    entry_date: str,
    description: str,
    made_by: str,
    lines: Sequence[JournalLine],
    reverses_entry_id: int | None = None,
) -> int:
    """Append one journal entry and its lines.

    The entry is rejected when it does not balance, when a line belongs to
    another entity, or when the lines use more than one currency.
    reverses_entry_id is set only when this entry undoes an earlier one.
    Use post_reversal for that. This function does not change the earlier entry.
    """
    prepared = _prepare_entry(
        conn,
        entity_id=entity_id,
        entry_date=entry_date,
        description=description,
        made_by=made_by,
        lines=lines,
        reverses_entry_id=reverses_entry_id,
    )
    with conn:
        entry_id = _insert_entry(conn, prepared, link_id=None)
        _recheck_stored_entry(conn, entry_id)
        return entry_id


def post_linked_entries(
    conn: sqlite3.Connection,
    *,
    first: JournalEntryDraft,
    second: JournalEntryDraft,
) -> tuple[int, int]:
    """Append one entry in each entity's books, or save neither.

    The two entries share a link id. They must be different entities, in the
    same currency, with the same total amount. Currency conversion is not
    applied.
    """
    prepared_first, prepared_second = _prepare_pair(conn, first, second)
    link_id = uuid.uuid4().hex
    with conn:
        first_id = _insert_entry(conn, prepared_first, link_id=link_id)
        second_id = _insert_entry(conn, prepared_second, link_id=link_id)
        _recheck_linked(conn, first_id, second_id)
        return first_id, second_id


def post_reversal(
    conn: sqlite3.Connection,
    *,
    entry_id: int,
    entry_date: str,
    made_by: str,
    description: str | None = None,
) -> int:
    """Append a reversal and return its id. The original entry stays as it was.

    A standalone entry is reversed on its own. One side of a linked pair
    reverses both sides together, under a new link id. If that pair cannot
    be posted, neither reversal is saved.
    """
    parsed_id = require_id(entry_id, "entry_id")
    original = conn.execute(
        """
        SELECT id, entity_id, description, link_id
        FROM journal_entries
        WHERE id = ?
        """,
        (parsed_id,),
    ).fetchone()
    if original is None:
        raise UnknownEntry(parsed_id)
    if original["link_id"] is not None:
        return _reverse_linked(
            conn,
            link_id=original["link_id"],
            requested_entry_id=parsed_id,
            entry_date=entry_date,
            made_by=made_by,
            description=description,
        )
    prepared = _prepare_entry(
        conn,
        entity_id=int(original["entity_id"]),
        entry_date=entry_date,
        description=_reversal_description(parsed_id, original["description"], description),
        made_by=made_by,
        lines=_swapped_lines(conn, parsed_id),
        reverses_entry_id=parsed_id,
    )
    with conn:
        new_id = _insert_entry(conn, prepared, link_id=None)
        _recheck_stored_entry(conn, new_id)
        return new_id


def _prepare_pair(
    conn: sqlite3.Connection,
    first: JournalEntryDraft,
    second: JournalEntryDraft,
) -> tuple[_PreparedEntry, _PreparedEntry]:
    if not isinstance(first, JournalEntryDraft) or not isinstance(second, JournalEntryDraft):
        raise TypeError("Each side of a linked posting must be a JournalEntryDraft.")
    prepared_first = _prepare_entry(
        conn,
        entity_id=first.entity_id,
        entry_date=first.entry_date,
        description=first.description,
        made_by=first.made_by,
        lines=first.lines,
        reverses_entry_id=None,
    )
    prepared_second = _prepare_entry(
        conn,
        entity_id=second.entity_id,
        entry_date=second.entry_date,
        description=second.description,
        made_by=second.made_by,
        lines=second.lines,
        reverses_entry_id=None,
    )
    _require_matching_pair(prepared_first, prepared_second)
    return prepared_first, prepared_second


def _prepare_entry(
    conn: sqlite3.Connection,
    *,
    entity_id: int,
    entry_date: str,
    description: str,
    made_by: str,
    lines: Sequence[JournalLine],
    reverses_entry_id: int | None,
) -> _PreparedEntry:
    owner_id = _existing_entity(conn, entity_id)
    parsed_lines = tuple(_parse_line(line) for line in lines)
    if not parsed_lines:
        raise ValueError("An entry must include at least one line.")
    prior_id = _same_entity_reversal(conn, owner_id, reverses_entry_id)
    accounts = _accounts_for_lines(conn, parsed_lines)
    currencies: list[str] = []
    for line in parsed_lines:
        account = accounts[line.account_id]
        account_entity_id = int(account["entity_id"])
        if account_entity_id != owner_id:
            raise ForeignEntityLine(line.account_id, account_entity_id, owner_id)
        currencies.append(str(account["currency"]))
    unique_currencies = set(currencies)
    if len(unique_currencies) != 1:
        raise MixedCurrency(unique_currencies)
    debits = sum(line.debit for line in parsed_lines)
    credits = sum(line.credit for line in parsed_lines)
    if debits != credits:
        raise UnbalancedEntry(debits, credits)
    return _PreparedEntry(
        entity_id=owner_id,
        entry_date=_require_date(entry_date),
        description=require_text(description, "description"),
        made_by=require_text(made_by, "made_by"),
        lines=parsed_lines,
        currency=currencies[0],
        amount=debits,
        reverses_entry_id=prior_id,
    )


def _require_matching_pair(first: _PreparedEntry, second: _PreparedEntry) -> None:
    if first.entity_id == second.entity_id:
        raise LinkedEntryMismatch(
            "Linked entries were rejected because both belong to the same entity. "
            "Nothing was saved."
        )
    if first.currency != second.currency:
        raise LinkedEntryMismatch(
            "Linked entries were rejected because their currencies do not match "
            f"({first.currency} and {second.currency}). Nothing was saved."
        )
    if first.amount != second.amount:
        raise LinkedEntryMismatch(
            "Linked entries were rejected because their amounts do not match "
            f"({first.amount} and {second.amount}). Nothing was saved."
        )


def _insert_entry(
    conn: sqlite3.Connection,
    prepared: _PreparedEntry,
    *,
    link_id: str | None,
) -> int:
    cursor = conn.execute(
        """
        INSERT INTO journal_entries (
            entity_id, entry_date, description, made_by, recorded_at,
            reverses_entry_id, link_id
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            prepared.entity_id,
            prepared.entry_date,
            prepared.description,
            prepared.made_by,
            utc_now(),
            prepared.reverses_entry_id,
            link_id,
        ),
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
            for line in prepared.lines
        ],
    )
    return entry_id


def _recheck_stored_entry(conn: sqlite3.Connection, entry_id: int) -> tuple[int, str]:
    """Read back one stored entry and reject it if a posting rule was missed."""
    bad_line = conn.execute(
        """
        SELECT line.account_id AS account_id, account.entity_id AS account_entity_id,
               entry.entity_id AS entry_entity_id
        FROM journal_lines AS line
        JOIN accounts AS account ON account.id = line.account_id
        JOIN journal_entries AS entry ON entry.id = line.journal_entry_id
        WHERE line.journal_entry_id = ?
          AND account.entity_id != entry.entity_id
        LIMIT 1
        """,
        (entry_id,),
    ).fetchone()
    if bad_line is not None:
        raise ForeignEntityLine(
            int(bad_line["account_id"]),
            int(bad_line["account_entity_id"]),
            int(bad_line["entry_entity_id"]),
        )
    stored_debits, stored_credits = conn.execute(
        """
        SELECT COALESCE(SUM(debit), 0), COALESCE(SUM(credit), 0)
        FROM journal_lines
        WHERE journal_entry_id = ?
        """,
        (entry_id,),
    ).fetchone()
    debits = int(stored_debits)
    credits = int(stored_credits)
    if debits != credits:
        raise UnbalancedEntry(debits, credits)
    currencies = {
        str(row["currency"])
        for row in conn.execute(
            """
            SELECT DISTINCT account.currency AS currency
            FROM journal_lines AS line
            JOIN accounts AS account ON account.id = line.account_id
            WHERE line.journal_entry_id = ?
            """,
            (entry_id,),
        )
    }
    if len(currencies) != 1:
        raise MixedCurrency(currencies)
    return debits, next(iter(currencies))


def _recheck_linked(conn: sqlite3.Connection, first_id: int, second_id: int) -> None:
    first_amount, first_currency = _recheck_stored_entry(conn, first_id)
    second_amount, second_currency = _recheck_stored_entry(conn, second_id)
    rows = conn.execute(
        """
        SELECT id, entity_id, link_id
        FROM journal_entries
        WHERE id IN (?, ?)
        """,
        (first_id, second_id),
    ).fetchall()
    link_ids = {row["link_id"] for row in rows}
    entity_ids = {int(row["entity_id"]) for row in rows}
    if (
        len(rows) != 2
        or len(link_ids) != 1
        or None in link_ids
        or len(entity_ids) != 2
        or first_amount != second_amount
        or first_currency != second_currency
    ):
        raise LinkedEntryMismatch(
            "Linked entries were rejected on recheck. Nothing was saved."
        )


def _reverse_linked(
    conn: sqlite3.Connection,
    *,
    link_id: str,
    requested_entry_id: int,
    entry_date: str,
    made_by: str,
    description: str | None,
) -> int:
    partners = conn.execute(
        """
        SELECT id, entity_id, description
        FROM journal_entries
        WHERE link_id = ?
        ORDER BY id
        """,
        (link_id,),
    ).fetchall()
    if len(partners) != 2 or not any(int(row["id"]) == requested_entry_id for row in partners):
        raise LedgerError(
            "A linked pair must contain two entries, so it was not reversed."
        )
    prepared_pair: list[_PreparedEntry] = []
    for partner in partners:
        partner_id = int(partner["id"])
        override = description if partner_id == requested_entry_id else None
        prepared_pair.append(
            _prepare_entry(
                conn,
                entity_id=int(partner["entity_id"]),
                entry_date=entry_date,
                description=_reversal_description(partner_id, partner["description"], override),
                made_by=made_by,
                lines=_swapped_lines(conn, partner_id),
                reverses_entry_id=partner_id,
            )
        )
    _require_matching_pair(prepared_pair[0], prepared_pair[1])
    new_link_id = uuid.uuid4().hex
    with conn:
        new_ids = [
            _insert_entry(conn, prepared, link_id=new_link_id) for prepared in prepared_pair
        ]
        _recheck_linked(conn, new_ids[0], new_ids[1])
    for new_id, prepared in zip(new_ids, prepared_pair, strict=True):
        if prepared.reverses_entry_id == requested_entry_id:
            return new_id
    raise RuntimeError("The reversal pair did not include the requested entry.")


def _swapped_lines(conn: sqlite3.Connection, entry_id: int) -> list[JournalLine]:
    rows = conn.execute(
        """
        SELECT account_id, debit, credit
        FROM journal_lines
        WHERE journal_entry_id = ?
        ORDER BY id
        """,
        (entry_id,),
    ).fetchall()
    return [
        JournalLine(account_id=int(row["account_id"]), debit=int(row["credit"]), credit=int(row["debit"]))
        for row in rows
    ]


def _reversal_description(entry_id: int, original_description: str, description: str | None) -> str:
    if description is None:
        return f"Reversal of entry {entry_id}: {original_description}"
    return require_text(description, "description")


def _existing_entity(conn: sqlite3.Connection, entity_id: object) -> int:
    parsed = require_id(entity_id, "entity_id")
    row = conn.execute("SELECT id FROM entities WHERE id = ?", (parsed,)).fetchone()
    if row is None:
        raise UnknownEntity(parsed)
    return parsed


def _same_entity_reversal(
    conn: sqlite3.Connection,
    entity_id: int,
    reverses_entry_id: int | None,
) -> int | None:
    if reverses_entry_id is None:
        return None
    parsed = require_id(reverses_entry_id, "reverses_entry_id")
    row = conn.execute(
        "SELECT entity_id FROM journal_entries WHERE id = ?",
        (parsed,),
    ).fetchone()
    if row is None:
        raise UnknownEntry(parsed)
    if int(row["entity_id"]) != entity_id:
        raise LedgerError("A reversal must belong to the same entity as the entry it reverses.")
    return parsed


def _accounts_for_lines(
    conn: sqlite3.Connection,
    lines: Sequence[JournalLine],
) -> dict[int, sqlite3.Row]:
    account_ids = [line.account_id for line in lines]
    placeholders = ", ".join("?" for _ in account_ids)
    rows = conn.execute(
        f"""
        SELECT id, entity_id, currency
        FROM accounts
        WHERE id IN ({placeholders})
        """,
        account_ids,
    ).fetchall()
    found = {int(row["id"]): row for row in rows}
    for account_id in account_ids:
        if account_id not in found:
            raise UnknownAccount(account_id)
    return found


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
    account_id = require_id(line.account_id, "account_id")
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
