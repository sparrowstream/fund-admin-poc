"""Prepare a capital call from the investor file and the fund settings.

Amounts are whole cents. Each investor is charged pro rata to commitment.
Any cents left over from rounding are given out one at a time, starting
with the lowest investor id, so the lines add up to the call exactly.
The same inputs always produce the same lines.

This file does not read data/test/answer_key.csv. There is no AI call.
"""

from __future__ import annotations

import csv
from datetime import date, timedelta
from pathlib import Path

import sqlite3

from agents.call_types import CallProposal, InvestorAmount
from ledger.db import require_text
from ledger.settings import (
    CALL_LIMIT,
    MAXIMUM_CALL_PERCENT,
    MINIMUM_NOTICE_BUSINESS_DAYS,
    UNFUNDED_COMMITMENT,
    setting_value,
)

DEFAULT_INVESTORS_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "test" / "investors.csv"
)


def propose(
    conn: sqlite3.Connection,
    *,
    fund_name: str,
    call_percent: int,
    purpose: str,
    due_date: str,
    notice_date: str,
    investors_path: Path | None = None,
) -> CallProposal:
    """Work out the call, or refuse it when a fund setting would be broken."""
    path = DEFAULT_INVESTORS_PATH if investors_path is None else Path(investors_path)
    _reject_answer_key(path)
    name = require_text(fund_name, "fund_name")
    call_purpose = require_text(purpose, "purpose")
    notice = _parse_date(notice_date, "notice_date")
    due = _parse_date(due_date, "due_date")
    percent = _percent(call_percent)

    entity = conn.execute(
        "SELECT id, type, base_currency FROM entities WHERE name = ?",
        (name,),
    ).fetchone()
    if entity is None or entity["type"] != "fund":
        return _refused(
            name, percent, call_purpose, notice, due, path,
            (f"{name} is not a fund on the ledger.",),
        )
    entity_id = int(entity["id"])
    currency = str(entity["base_currency"])
    investors = _investors_for_fund(path, name)
    if not investors:
        return _refused(
            name, percent, call_purpose, notice, due, path,
            (f"No investors for {name} are in the investor file.",),
            entity_id=entity_id,
            currency=currency,
        )
    if any(investor["currency"] != currency for investor in investors):
        return _refused(
            name, percent, call_purpose, notice, due, path,
            ("An investor currency does not match the fund.",),
            entity_id=entity_id,
            currency=currency,
        )

    reasons = _broken_rules(conn, entity_id, percent, notice, due, investors)
    total, amounts = _allocate(investors, percent)
    lines = tuple(
        InvestorAmount(
            investor_id=investor["investor_id"],
            investor_name=investor["name"],
            commitment_cents=investor["commitment_cents"],
            amount_cents=amount,
        )
        for investor, amount in zip(investors, amounts)
    )
    return CallProposal(
        fund_name=name,
        entity_id=entity_id,
        currency=currency,
        call_percent=percent,
        purpose=call_purpose,
        notice_date=notice.isoformat(),
        due_date=due.isoformat(),
        call_total_cents=total,
        investors_path=str(path),
        lines=lines,
        accepted=not reasons,
        reasons=tuple(reasons),
    )


def _broken_rules(
    conn: sqlite3.Connection,
    entity_id: int,
    percent: int,
    notice: date,
    due: date,
    investors: list[dict[str, object]],
) -> list[str]:
    """Return every fund-setting breach. An empty list means the call may proceed."""
    reasons: list[str] = []
    on_date = notice.isoformat()
    notice_days = _whole_number(
        setting_value(conn, entity_id, MINIMUM_NOTICE_BUSINESS_DAYS, on_date),
        "minimum notice period",
        reasons,
    )
    maximum = _whole_number(
        setting_value(conn, entity_id, MAXIMUM_CALL_PERCENT, on_date),
        "maximum call percentage",
        reasons,
    )
    limit = setting_value(conn, entity_id, CALL_LIMIT, on_date)
    if limit is None:
        reasons.append("The fund has no call limit setting.")
    elif limit != UNFUNDED_COMMITMENT:
        reasons.append("The call limit setting is not unfunded commitment.")

    if maximum is not None and percent > maximum:
        reasons.append(
            f"Call percentage {percent} is above the maximum of {maximum} "
            "percent of commitment."
        )
    if notice_days is not None and due < _add_business_days(notice, notice_days):
        reasons.append(
            f"Due date {due.isoformat()} is less than {notice_days} business days "
            f"after notice date {notice.isoformat()}."
        )
    if limit == UNFUNDED_COMMITMENT:
        _amounts_within_unfunded(conn, entity_id, investors, percent, reasons)
        if maximum is not None:
            _amounts_within_percent(investors, percent, maximum, reasons)
    return reasons


def _amounts_within_unfunded(
    conn: sqlite3.Connection,
    entity_id: int,
    investors: list[dict[str, object]],
    percent: int,
    reasons: list[str],
) -> None:
    total, amounts = _allocate(investors, percent)
    if sum(amounts) != total:
        reasons.append("The investor amounts do not add up to the call.")
    for investor, amount in zip(investors, amounts):
        commitment = int(investor["commitment_cents"])
        unfunded = commitment - _already_called(conn, entity_id, str(investor["investor_id"]))
        if amount > unfunded:
            reasons.append(
                f"{investor['investor_id']} call of {amount} cents is above the "
                f"unfunded commitment of {unfunded} cents."
            )


def _amounts_within_percent(
    investors: list[dict[str, object]],
    percent: int,
    maximum: int,
    reasons: list[str],
) -> None:
    _total, amounts = _allocate(investors, percent)
    for investor, amount in zip(investors, amounts):
        commitment = int(investor["commitment_cents"])
        if amount * 100 > commitment * maximum:
            reasons.append(
                f"{investor['investor_id']} call of {amount} cents is above "
                f"{maximum} percent of that investor's commitment."
            )


def _allocate(
    investors: list[dict[str, object]], percent: int
) -> tuple[int, list[int]]:
    """Split the call in whole cents. Leftover cents follow investor id order."""
    total_commitment = sum(int(investor["commitment_cents"]) for investor in investors)
    call_total = total_commitment * percent // 100
    amounts = [
        int(investor["commitment_cents"]) * percent // 100 for investor in investors
    ]
    leftover = call_total - sum(amounts)
    count = len(amounts)
    index = 0
    while leftover > 0:
        amounts[index % count] += 1
        leftover -= 1
        index += 1
    return call_total, amounts


def _already_called(conn: sqlite3.Connection, entity_id: int, investor_id: str) -> int:
    row = conn.execute(
        """
        SELECT COALESCE(SUM(line.credit - line.debit), 0) AS called
        FROM accounts AS account
        JOIN journal_lines AS line ON line.account_id = account.id
        WHERE account.entity_id = ? AND account.name = ?
        """,
        (entity_id, f"{investor_id} called capital"),
    ).fetchone()
    return int(row["called"])


def _investors_for_fund(path: Path, fund_name: str) -> list[dict[str, object]]:
    rows = _read_investors(path)
    chosen = [row for row in rows if row["fund_name"] == fund_name]
    ids = [str(row["investor_id"]) for row in chosen]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Investor ids for {fund_name} are not unique.")
    chosen.sort(key=lambda row: str(row["investor_id"]))
    return chosen


def _read_investors(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8", newline="") as handle:
        raw_rows = list(csv.DictReader(handle))
    investors: list[dict[str, object]] = []
    for raw in raw_rows:
        investors.append(
            {
                "investor_id": require_text(raw["investor_id"], "investor_id"),
                "name": require_text(raw["name"], "name"),
                "fund_name": require_text(raw["fund_name"], "fund_name"),
                "currency": require_text(raw["currency"], "currency"),
                "commitment_cents": _cents(raw["commitment"]),
            }
        )
    return investors


def _whole_number(value: str | None, label: str, reasons: list[str]) -> int | None:
    if value is None:
        reasons.append(f"The fund has no {label} setting.")
        return None
    try:
        number = int(value)
    except ValueError:
        reasons.append(f"The {label} setting is not a whole number.")
        return None
    if number < 0:
        reasons.append(f"The {label} setting is negative.")
        return None
    return number


def _add_business_days(start: date, days: int) -> date:
    """The date that is `days` weekdays after start. Weekends are skipped."""
    current = start
    remaining = days
    while remaining > 0:
        current += timedelta(days=1)
        if current.weekday() < 5:
            remaining -= 1
    return current


def _percent(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("call_percent must be a whole number.")
    if value <= 0:
        raise ValueError("call_percent must be a positive whole number.")
    return value


def _parse_date(value: object, field: str) -> date:
    text = require_text(value, field)
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"{field} must be a date in YYYY-MM-DD form.") from exc


def _cents(value: object) -> int:
    text = require_text(value, "commitment")
    whole, separator, frac = text.partition(".")
    if separator != "." or not whole.isdecimal() or not frac.isdecimal() or len(frac) != 2:
        raise ValueError(f"Commitment {text} must be a positive amount with cents.")
    cents = int(whole) * 100 + int(frac)
    if cents <= 0:
        raise ValueError("Commitment must be greater than zero.")
    return cents


def _reject_answer_key(path: Path) -> None:
    if path.name == "answer_key.csv":
        raise RuntimeError("The capital call agents must not read the answer key.")


def _refused(
    fund_name: str,
    percent: int,
    purpose: str,
    notice: date,
    due: date,
    path: Path,
    reasons: tuple[str, ...],
    *,
    entity_id: int | None = None,
    currency: str = "",
) -> CallProposal:
    return CallProposal(
        fund_name=fund_name,
        entity_id=entity_id,
        currency=currency,
        call_percent=percent,
        purpose=purpose,
        notice_date=notice.isoformat(),
        due_date=due.isoformat(),
        call_total_cents=0,
        investors_path=str(path),
        lines=(),
        accepted=False,
        reasons=reasons,
    )
