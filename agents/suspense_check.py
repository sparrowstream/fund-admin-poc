"""Age the cash still sitting in a fund's Cash suspense account.

Each open amount is taken from the journal. It is explained by that
payment's open exception: unmatched cash belongs to operations, and cash
held for a sanctions match, a high-risk country, a third-party payer, or
the payment method belongs to the owner named on that exception. Any amount
with no such open exception is unexplained.

The check passes only when those amounts add up exactly to the Cash suspense
balance and none of them are unexplained.

This file does not read data/test/answer_key.csv. The suspense check must
not read the answer key. There is no AI call.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from datetime import date

from ledger.db import require_id
from ledger.exceptions import OPERATIONS, open_exceptions

SUSPENSE_ACCOUNT = "Cash suspense"
UNMATCHED = "unmatched"
HELD_PENDING = "held pending review"
UNEXPLAINED = "UNEXPLAINED"
HELD_TYPES = (
    "sanctions_match",
    "high_risk_country",
    "third_party_payer",
    "payment_method",
)
_HELD = frozenset(HELD_TYPES)
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_RECEIPT = re.compile(r"Cash received (\S+) from .+ on \d{4}-\d{2}-\d{2}")
_APPLY = re.compile(r"Apply (\S+) to [A-Za-z0-9-]+ capital call due \d{4}-\d{2}-\d{2}")


@dataclass(frozen=True)
class SuspenseItem:
    """One amount still sitting in Cash suspense."""

    payment_ref: str | None
    investor_id: str | None
    amount_cents: int
    currency: str
    value_date: str
    age_days: int
    reason: str
    owner: str | None
    exception_type: str | None


@dataclass(frozen=True)
class SuspenseCheckResult:
    """The open suspense items, their total, and whether the check passed."""

    entity_id: int
    as_of_date: str
    items: tuple[SuspenseItem, ...]
    total_cents: int
    balance_cents: int
    passed: bool


@dataclass
class _Bucket:
    payment_ref: str | None
    currency: str
    credit: int = 0
    debit: int = 0
    value_date: str = ""


def suspense_check(
    conn: sqlite3.Connection,
    entity_id: int,
    as_of_date: str,
) -> SuspenseCheckResult:
    """List cash still in suspense and say whether every amount is explained.

    Amounts come from journal lines on Cash suspense dated on or before
    as_of_date. The explanation comes from the payment's current open
    exception. The result passes when the items add up to that balance and
    every item has a known reason.
    """
    parsed_id = require_id(entity_id, "entity_id")
    as_of = _require_date(as_of_date)
    _require_entity(conn, parsed_id)
    lines = _suspense_lines(conn, parsed_id, as_of.isoformat())
    balance = sum(int(row["credit"]) - int(row["debit"]) for row in lines)
    explanations = _open_by_payment(conn, parsed_id)
    items: list[SuspenseItem] = []
    for bucket in _buckets(lines):
        amount = bucket.credit - bucket.debit
        if amount <= 0 or not bucket.value_date:
            continue
        reason, owner, investor_id, exception_type = _explain(
            explanations.get(bucket.payment_ref, []) if bucket.payment_ref else []
        )
        items.append(
            SuspenseItem(
                payment_ref=bucket.payment_ref,
                investor_id=investor_id,
                amount_cents=amount,
                currency=bucket.currency,
                value_date=bucket.value_date,
                age_days=(as_of - date.fromisoformat(bucket.value_date)).days,
                reason=reason,
                owner=owner,
                exception_type=exception_type,
            )
        )
    items.sort(key=lambda item: (item.value_date, item.payment_ref or "", item.amount_cents))
    total = sum(item.amount_cents for item in items)
    passed = total == balance and all(item.reason != UNEXPLAINED for item in items)
    return SuspenseCheckResult(
        entity_id=parsed_id,
        as_of_date=as_of.isoformat(),
        items=tuple(items),
        total_cents=total,
        balance_cents=balance,
        passed=passed,
    )


def _require_date(value: str) -> date:
    if not isinstance(value, str) or _DATE.fullmatch(value) is None:
        raise ValueError("as_of_date must be YYYY-MM-DD.")
    return date.fromisoformat(value)


def _require_entity(conn: sqlite3.Connection, entity_id: int) -> None:
    row = conn.execute("SELECT id FROM entities WHERE id = ?", (entity_id,)).fetchone()
    if row is None:
        raise RuntimeError(f"No entity with id {entity_id}.")


def _suspense_lines(
    conn: sqlite3.Connection,
    entity_id: int,
    as_of_date: str,
) -> list[sqlite3.Row]:
    return conn.execute(
        """
        SELECT journal_entries.id AS entry_id,
               journal_entries.entry_date AS entry_date,
               journal_entries.description AS description,
               accounts.currency AS currency,
               journal_lines.debit AS debit,
               journal_lines.credit AS credit
        FROM journal_lines
        JOIN journal_entries ON journal_entries.id = journal_lines.journal_entry_id
        JOIN accounts ON accounts.id = journal_lines.account_id
        WHERE journal_entries.entity_id = ?
          AND accounts.name = ?
          AND journal_entries.entry_date <= ?
        ORDER BY journal_entries.entry_date, journal_entries.id, journal_lines.id
        """,
        (entity_id, SUSPENSE_ACCOUNT, as_of_date),
    ).fetchall()


def _buckets(lines: list[sqlite3.Row]) -> list[_Bucket]:
    grouped: dict[tuple[str, str], _Bucket] = {}
    for row in lines:
        ref = _payment_ref(str(row["description"]))
        if ref is None:
            key = ("entry", str(row["entry_id"]))
        else:
            key = ("payment", ref)
        bucket = grouped.get(key)
        if bucket is None:
            bucket = _Bucket(payment_ref=ref, currency=str(row["currency"]))
            grouped[key] = bucket
        credit = int(row["credit"])
        bucket.debit += int(row["debit"])
        bucket.credit += credit
        if credit > 0:
            entry_date = str(row["entry_date"])
            if not bucket.value_date or entry_date < bucket.value_date:
                bucket.value_date = entry_date
    return list(grouped.values())


def _payment_ref(description: str) -> str | None:
    receipt = _RECEIPT.search(description)
    if receipt is not None:
        return receipt.group(1)
    applied = _APPLY.search(description)
    if applied is not None:
        return applied.group(1)
    return None


def _open_by_payment(
    conn: sqlite3.Connection,
    entity_id: int,
) -> dict[str, list[sqlite3.Row]]:
    grouped: dict[str, list[sqlite3.Row]] = {}
    for row in open_exceptions(conn, entity_id=entity_id):
        if row["status"] != "open" or row["payment_ref"] is None:
            continue
        grouped.setdefault(str(row["payment_ref"]), []).append(row)
    return grouped


def _explain(
    rows: list[sqlite3.Row],
) -> tuple[str, str | None, str | None, str | None]:
    """Return reason, owner, investor id, and exception type."""
    held = [row for row in rows if str(row["exception_type"]) in _HELD]
    for exception_type in HELD_TYPES:
        matches = [row for row in held if str(row["exception_type"]) == exception_type]
        if matches:
            row = matches[0]
            return (
                HELD_PENDING,
                str(row["owner"]),
                _text(row["investor_id"]),
                str(row["exception_type"]),
            )
    unmatched = [
        row
        for row in rows
        if str(row["exception_type"]) == UNMATCHED and str(row["owner"]) == OPERATIONS
    ]
    if unmatched:
        row = unmatched[0]
        return (UNMATCHED, OPERATIONS, _text(row["investor_id"]), UNMATCHED)
    investor_id = None
    for row in rows:
        investor_id = _text(row["investor_id"])
        if investor_id is not None:
            break
    return (UNEXPLAINED, None, investor_id, None)


def _text(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return text
