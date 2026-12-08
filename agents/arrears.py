"""Outstanding capital calls, read from the ledger.

A line is outstanding when the amount called is greater than the amounts
applied from payments whose bank value date is on or before the as-of date.
The value date is the date on the cash receipt, not the date the journal
entry was recorded.

Only lines whose due date has passed are returned. The stage follows the
fund's weekday settings. A payment held for compliance or MLRO review
replaces that stage with an internal marker that is never put in a letter.
An unmatched suspense amount equal to the outstanding is flagged beside
the stage.

This file does not read data/test/answer_key.csv. The arrears calculation
must not read the answer key. There is no AI call.
"""

from __future__ import annotations

import csv
import re
import sqlite3
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from agents.call_checker import _weekdays_after
from agents.suspense_check import HELD_PENDING, UNMATCHED, suspense_check
from ledger.db import require_id, require_text
from ledger.exceptions import COMPLIANCE, MLRO
from ledger.settings import (
    DEFAULT_INTEREST_RATE,
    FIRST_REMINDER_BUSINESS_DAYS,
    GP_ESCALATION_BUSINESS_DAYS,
    SECOND_REMINDER_BUSINESS_DAYS,
    setting_value,
)

_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CALLS_PATH = _ROOT / "data" / "test" / "calls.csv"
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_CALL = re.compile(
    r"^Capital call (.*) for (.*) \(([A-Za-z0-9-]+)\), due (\d{4}-\d{2}-\d{2})(?:, call (\d+))?$"
)
_APPLY = re.compile(
    r"^Apply (\S+) to ([A-Za-z0-9-]+) capital call due (\d{4}-\d{2}-\d{2})$"
)
_RECEIPT = re.compile(r"^Cash received (\S+) from .+ on (\d{4}-\d{2}-\d{2})$")
_RECEIVABLE = " capital call receivable"
_HELD_OWNERS = frozenset({COMPLIANCE, MLRO})
_STAGES = ("none", "first_reminder", "second_reminder", "gp_escalation")


@dataclass(frozen=True)
class ArrearsItem:
    """One posted capital-call line that is still unpaid after its due date."""

    investor_id: str
    investor_name: str
    call_reference: str
    amount_called_cents: int
    amount_paid_cents: int
    outstanding_cents: int
    currency: str
    due_date: str
    weekdays_overdue: int
    stage: str
    possible_unidentified_payment: bool


def arrears(
    conn: sqlite3.Connection,
    entity_id: int,
    as_of_date: str,
    *,
    calls_path: Path | None = None,
) -> tuple[ArrearsItem, ...]:
    """List unpaid call lines whose due date is before as_of_date."""
    owner_id = require_id(entity_id, "entity_id")
    as_of = _require_date(as_of_date, "as_of_date")
    _require_entity(conn, owner_id)
    calls_file = DEFAULT_CALLS_PATH if calls_path is None else Path(calls_path)
    _reject_answer_key(calls_file)
    fund_name = _fund_name(conn, owner_id)
    references = _references(calls_file, fund_name)
    first = _whole_setting(conn, owner_id, FIRST_REMINDER_BUSINESS_DAYS, as_of.isoformat())
    second = _whole_setting(conn, owner_id, SECOND_REMINDER_BUSINESS_DAYS, as_of.isoformat())
    escalation = _whole_setting(conn, owner_id, GP_ESCALATION_BUSINESS_DAYS, as_of.isoformat())
    _interest_setting(conn, owner_id, as_of.isoformat())
    receipt_dates = _receipt_value_dates(conn, owner_id)
    paid = _paid_by_value_date(conn, owner_id, as_of, receipt_dates)
    held = _held_investors(conn, owner_id, as_of.isoformat())
    unmatched = _unmatched_amounts(conn, owner_id, as_of.isoformat())
    items: list[ArrearsItem] = []
    for call in _posted_calls(conn, owner_id):
        due = date.fromisoformat(call["due_date"])
        if as_of <= due:
            continue
        called = call["amount_called_cents"]
        amount_paid = paid.get((call["investor_id"], call["due_date"]), 0)
        outstanding = called - amount_paid
        if outstanding <= 0:
            continue
        reference = references.get((call["investor_id"], call["due_date"]))
        if reference is None:
            raise RuntimeError(
                f"{call['investor_id']} due {call['due_date']} has no payment reference "
                "in the call file."
            )
        overdue = _weekdays_overdue(due, as_of)
        stage = _stage(overdue, first, second, escalation)
        if call["investor_id"] in held:
            stage = "do_not_chase_payment_held"
        items.append(
            ArrearsItem(
                investor_id=call["investor_id"],
                investor_name=call["investor_name"],
                call_reference=reference,
                amount_called_cents=called,
                amount_paid_cents=amount_paid,
                outstanding_cents=outstanding,
                currency=call["currency"],
                due_date=call["due_date"],
                weekdays_overdue=overdue,
                stage=stage,
                possible_unidentified_payment=outstanding in unmatched,
            )
        )
    items.sort(key=lambda item: (item.due_date, item.investor_id, item.call_reference))
    return tuple(items)


def _weekdays_overdue(due: date, as_of: date) -> int:
    """Weekdays after due, up to and including as_of.

    The count uses the same weekday helper as the capital-call notice period.
    A weekend day does not add to the count.
    """
    if as_of <= due:
        return 0
    count = 0
    while True:
        reached = _weekdays_after(due, count + 1)
        if reached > as_of:
            return count
        count += 1


def _stage(weekdays: int, first: int, second: int, escalation: int) -> str:
    if weekdays < first:
        return _STAGES[0]
    if weekdays < second:
        return _STAGES[1]
    if weekdays < escalation:
        return _STAGES[2]
    return _STAGES[3]


def _posted_calls(conn: sqlite3.Connection, entity_id: int) -> list[dict[str, object]]:
    rows = conn.execute(
        """
        SELECT journal_entries.description AS description,
               accounts.name AS account_name,
               accounts.currency AS currency,
               journal_lines.debit AS debit
        FROM journal_entries
        JOIN journal_lines ON journal_lines.journal_entry_id = journal_entries.id
        JOIN accounts ON accounts.id = journal_lines.account_id
        WHERE journal_entries.entity_id = ?
          AND journal_lines.debit > 0
          AND accounts.name LIKE '% capital call receivable'
        """,
        (entity_id,),
    ).fetchall()
    grouped: dict[tuple[str, str], dict[str, object]] = {}
    for row in rows:
        match = _CALL.fullmatch(str(row["description"]))
        account_name = str(row["account_name"])
        if match is None or not account_name.endswith(_RECEIVABLE):
            continue
        investor_id = match.group(3)
        if account_name[: -len(_RECEIVABLE)] != investor_id:
            continue
        key = (investor_id, match.group(4))
        slot = grouped.get(key)
        if slot is None:
            grouped[key] = {
                "investor_id": investor_id,
                "investor_name": match.group(2).strip(),
                "due_date": match.group(4),
                "currency": str(row["currency"]),
                "amount_called_cents": int(row["debit"]),
            }
        else:
            slot["amount_called_cents"] = int(slot["amount_called_cents"]) + int(row["debit"])
    return list(grouped.values())


def _receipt_value_dates(conn: sqlite3.Connection, entity_id: int) -> dict[str, str]:
    """Bank value date printed on each cash receipt, keyed by entry reference."""
    rows = conn.execute(
        """
        SELECT description FROM journal_entries
        WHERE entity_id = ?
        """,
        (entity_id,),
    ).fetchall()
    found: dict[str, str] = {}
    ambiguous: set[str] = set()
    for row in rows:
        match = _RECEIPT.fullmatch(str(row["description"]))
        if match is None:
            continue
        entry_ref = match.group(1)
        value_date = match.group(2)
        previous = found.get(entry_ref)
        if previous is not None and previous != value_date:
            ambiguous.add(entry_ref)
        found[entry_ref] = value_date
    for entry_ref in ambiguous:
        found.pop(entry_ref, None)
    return found


def _paid_by_value_date(
    conn: sqlite3.Connection,
    entity_id: int,
    as_of: date,
    receipt_dates: dict[str, str],
) -> dict[tuple[str, str], int]:
    """Receivable credits whose receipt value date is on or before as_of."""
    rows = conn.execute(
        """
        SELECT journal_entries.description AS description,
               journal_lines.credit AS credit
        FROM journal_entries
        JOIN journal_lines ON journal_lines.journal_entry_id = journal_entries.id
        JOIN accounts ON accounts.id = journal_lines.account_id
        WHERE journal_entries.entity_id = ?
          AND journal_lines.credit > 0
          AND accounts.name LIKE '% capital call receivable'
        """,
        (entity_id,),
    ).fetchall()
    totals: dict[tuple[str, str], int] = {}
    as_of_text = as_of.isoformat()
    for row in rows:
        match = _APPLY.fullmatch(str(row["description"]))
        if match is None:
            continue
        value_date = receipt_dates.get(match.group(1))
        if value_date is None or value_date > as_of_text:
            continue
        key = (match.group(2), match.group(3))
        totals[key] = totals.get(key, 0) + int(row["credit"])
    return totals


def _held_investors(conn: sqlite3.Connection, entity_id: int, as_of_date: str) -> set[str]:
    """Investors with cash held for a compliance or MLRO review."""
    found: set[str] = set()
    for item in suspense_check(conn, entity_id, as_of_date).items:
        if item.reason != HELD_PENDING or item.investor_id is None:
            continue
        if item.owner not in _HELD_OWNERS:
            continue
        if item.value_date > as_of_date:
            continue
        found.add(item.investor_id)
    return found


def _unmatched_amounts(conn: sqlite3.Connection, entity_id: int, as_of_date: str) -> set[int]:
    """Unmatched suspense amounts whose value date is on or before as_of."""
    found: set[int] = set()
    for item in suspense_check(conn, entity_id, as_of_date).items:
        if item.reason != UNMATCHED or item.value_date > as_of_date:
            continue
        found.add(item.amount_cents)
    return found


def _references(path: Path, fund_name: str) -> dict[tuple[str, str], str]:
    _reject_answer_key(path)
    found: dict[tuple[str, str], str] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            if str(raw.get("fund_name") or "").strip() != fund_name:
                continue
            investor_id = str(raw.get("investor_id") or "").strip()
            due_date = str(raw.get("due_date") or "").strip()
            reference = str(raw.get("payment_reference") or "").strip()
            if not investor_id or not due_date or not reference:
                continue
            key = (investor_id, due_date)
            previous = found.get(key)
            if previous is not None and previous != reference:
                raise RuntimeError(
                    f"{investor_id} due {due_date} has more than one payment reference."
                )
            found[key] = reference
    return found


def _whole_setting(conn: sqlite3.Connection, entity_id: int, name: str, on_date: str) -> int:
    raw = setting_value(conn, entity_id, name, on_date)
    if raw is None or not str(raw).strip().isdecimal():
        raise ValueError(f"The fund has no whole-number {name} setting on {on_date}.")
    return int(str(raw).strip())


def _interest_setting(conn: sqlite3.Connection, entity_id: int, on_date: str) -> str:
    raw = setting_value(conn, entity_id, DEFAULT_INTEREST_RATE, on_date)
    if raw is None or not str(raw).strip():
        raise ValueError(
            f"The fund has no {DEFAULT_INTEREST_RATE} setting on {on_date}."
        )
    return str(raw).strip()


def _fund_name(conn: sqlite3.Connection, entity_id: int) -> str:
    row = conn.execute("SELECT name FROM entities WHERE id = ?", (entity_id,)).fetchone()
    if row is None:
        raise RuntimeError(f"No entity with id {entity_id}.")
    return str(row["name"])


def _require_entity(conn: sqlite3.Connection, entity_id: int) -> None:
    row = conn.execute("SELECT id FROM entities WHERE id = ?", (entity_id,)).fetchone()
    if row is None:
        raise RuntimeError(f"No entity with id {entity_id}.")


def _require_date(value: object, field: str) -> date:
    text = require_text(value, field) if isinstance(value, str) else ""
    if not isinstance(value, str) or _DATE.fullmatch(value) is None:
        raise ValueError(f"{field} must be YYYY-MM-DD.")
    return date.fromisoformat(text)


def _reject_answer_key(path: Path) -> None:
    if path.name == "answer_key.csv":
        raise RuntimeError("The arrears calculation must not read the answer key.")
