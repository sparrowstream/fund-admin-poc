"""Check a capital call again, without using the maker's code.

Every amount is recalculated from the investor file. Every fund setting
is applied again. The report agrees only when both the amounts and the
rules match. This file does not read data/test/answer_key.csv.
There is no AI call.
"""

from __future__ import annotations

import csv
from datetime import date, timedelta
from pathlib import Path

import sqlite3

from agents.call_types import CallProposal, CheckReport
from ledger.db import require_text
from ledger.settings import (
    CALL_LIMIT,
    MAXIMUM_CALL_PERCENT,
    MINIMUM_NOTICE_BUSINESS_DAYS,
    UNFUNDED_COMMITMENT,
    setting_value,
)


def check(conn: sqlite3.Connection, proposal: CallProposal) -> CheckReport:
    """Agree or disagree with the maker's proposal, and give the reasons."""
    path = Path(proposal.investors_path)
    if path.name == "answer_key.csv":
        raise RuntimeError("The capital call agents must not read the answer key.")
    if proposal.entity_id is None:
        return CheckReport(False, ("The proposal does not name a fund on the ledger.",))

    holders = _holders(path, proposal.fund_name)
    problems: list[str] = []
    problems.extend(_setting_problems(conn, proposal, holders))
    worked_total, worked = _shares(holders, proposal.call_percent)
    if proposal.call_total_cents != worked_total:
        problems.append(
            f"Call total {proposal.call_total_cents} cents does not match "
            f"the recomputed total {worked_total} cents."
        )
    proposed = {line.investor_id: line for line in proposal.lines}
    if set(proposed) != set(worked):
        problems.append("The proposal's investors do not match the investor file.")
    for investor_id, amount in worked.items():
        line = proposed.get(investor_id)
        if line is None:
            continue
        if line.amount_cents != amount:
            problems.append(
                f"{investor_id} amount {line.amount_cents} cents does not match "
                f"the recomputed amount {amount} cents."
            )
    if problems:
        return CheckReport(False, tuple(problems))
    return CheckReport(True, ())


def _setting_problems(
    conn: sqlite3.Connection,
    proposal: CallProposal,
    holders: list[dict[str, object]],
) -> list[str]:
    found: list[str] = []
    entity_id = proposal.entity_id
    if entity_id is None:
        return ["The proposal does not name a fund on the ledger."]
    as_of = proposal.notice_date
    notice_needed = _as_int(
        setting_value(conn, entity_id, MINIMUM_NOTICE_BUSINESS_DAYS, as_of),
        "minimum notice period",
        found,
    )
    cap = _as_int(
        setting_value(conn, entity_id, MAXIMUM_CALL_PERCENT, as_of),
        "maximum call percentage",
        found,
    )
    limit = setting_value(conn, entity_id, CALL_LIMIT, as_of)
    if limit is None:
        found.append("The fund has no call limit setting.")
    elif limit != UNFUNDED_COMMITMENT:
        found.append("The call limit setting is not unfunded commitment.")

    if cap is not None and proposal.call_percent > cap:
        found.append(
            f"Call percentage {proposal.call_percent} is above the maximum of "
            f"{cap} percent of commitment."
        )
    notice = date.fromisoformat(proposal.notice_date)
    due = date.fromisoformat(proposal.due_date)
    if notice_needed is not None and due < _weekdays_after(notice, notice_needed):
        found.append(
            f"Due date {proposal.due_date} is less than {notice_needed} business days "
            f"after notice date {proposal.notice_date}."
        )

    shares = _share_list(holders, proposal.call_percent)
    if limit == UNFUNDED_COMMITMENT:
        for holder, amount in zip(holders, shares):
            commitment = int(holder["commitment_cents"])
            drawn = _drawn(conn, entity_id, str(holder["investor_id"]))
            room = commitment - drawn
            if amount > room:
                found.append(
                    f"{holder['investor_id']} call of {amount} cents is above the "
                    f"unfunded commitment of {room} cents."
                )
    if cap is not None:
        for holder, amount in zip(holders, shares):
            commitment = int(holder["commitment_cents"])
            if amount * 100 > commitment * cap:
                found.append(
                    f"{holder['investor_id']} call of {amount} cents is above "
                    f"{cap} percent of that investor's commitment."
                )
    return found


def _shares(
    holders: list[dict[str, object]], percent: int
) -> tuple[int, dict[str, int]]:
    """Pro rata cents. Spare cents go to investor ids in sorted order."""
    ordered = sorted(holders, key=lambda holder: str(holder["investor_id"]))
    amounts = _share_list(ordered, percent)
    total_commitment = sum(int(holder["commitment_cents"]) for holder in ordered)
    call_total = total_commitment * percent // 100
    return call_total, {
        str(holder["investor_id"]): amount for holder, amount in zip(ordered, amounts)
    }


def _share_list(holders: list[dict[str, object]], percent: int) -> list[int]:
    ordered = sorted(holders, key=lambda holder: str(holder["investor_id"]))
    total_commitment = sum(int(holder["commitment_cents"]) for holder in ordered)
    call_total = total_commitment * percent // 100
    amounts = [int(holder["commitment_cents"]) * percent // 100 for holder in ordered]
    spare = call_total - sum(amounts)
    slot = 0
    size = len(amounts)
    while spare > 0:
        amounts[slot % size] += 1
        spare -= 1
        slot += 1
    return amounts


def _drawn(conn: sqlite3.Connection, entity_id: int, investor_id: str) -> int:
    row = conn.execute(
        """
        SELECT COALESCE(SUM(journal_lines.credit - journal_lines.debit), 0) AS drawn
        FROM journal_lines
        JOIN accounts ON accounts.id = journal_lines.account_id
        WHERE accounts.entity_id = ? AND accounts.name = ?
        """,
        (entity_id, f"{investor_id} called capital"),
    ).fetchone()
    return int(row["drawn"])


def _holders(path: Path, fund_name: str) -> list[dict[str, object]]:
    with path.open(encoding="utf-8", newline="") as handle:
        raw_rows = list(csv.DictReader(handle))
    holders: list[dict[str, object]] = []
    for raw in raw_rows:
        if raw["fund_name"] != fund_name:
            continue
        whole, dot, frac = require_text(raw["commitment"], "commitment").partition(".")
        if dot != "." or not whole.isdecimal() or len(frac) != 2 or not frac.isdecimal():
            raise ValueError("Commitment must be a positive amount with cents.")
        holders.append(
            {
                "investor_id": require_text(raw["investor_id"], "investor_id"),
                "name": require_text(raw["name"], "name"),
                "commitment_cents": int(whole) * 100 + int(frac),
            }
        )
    holders.sort(key=lambda holder: str(holder["investor_id"]))
    return holders


def _as_int(value: str | None, label: str, found: list[str]) -> int | None:
    if value is None:
        found.append(f"The fund has no {label} setting.")
        return None
    try:
        number = int(value)
    except ValueError:
        found.append(f"The {label} setting is not a whole number.")
        return None
    return number


def _weekdays_after(start: date, days: int) -> date:
    cursor = start
    left = days
    while left > 0:
        cursor += timedelta(days=1)
        if cursor.weekday() < 5:
            left -= 1
    return cursor
