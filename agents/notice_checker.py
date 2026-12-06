"""Check investor notices without using the writer's code.

Each notice must show that investor's amount, currency, due date, and
payment reference, the fund's own receiving account, and no other numbers
from the wording. The investor's own bank account must not appear. The
notice date is at the top and must meet the fund's minimum notice period.
Any failure rejects the whole call.

This file does not read data/test/answer_key.csv. There is no AI call.
"""

from __future__ import annotations

import csv
import re
import sqlite3
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from pathlib import Path

from agents.notice_types import NoticeCheck
from ledger.db import require_text
from ledger.settings import (
    MINIMUM_NOTICE_BUSINESS_DAYS,
    RECEIVING_ACCOUNT_NUMBER,
    RECEIVING_BANK_BIC,
    RECEIVING_BANK_CURRENCY,
    RECEIVING_BANK_NAME,
    setting_value,
)

# Placeholders the wording must include. notice_date is optional: the filler
# may write it, and this checker allows that same date.
_REQUIRED = (
    "investor_name",
    "amount",
    "currency",
    "due_date",
    "payment_reference",
    "bank_details",
)
_TOKENS = _REQUIRED + ("notice_date",)

_DIGIT = re.compile(r"[0-9]")
_DESCRIPTION = re.compile(
    r"^Capital call (.*) for (.*) \(([A-Za-z0-9-]+)\), due (\d{4}-\d{2}-\d{2})(?:, call (\d+))?$"
)
_RECEIVABLE = " capital call receivable"
_PLAIN = str.maketrans(
    {
        "\u00a0": " ",
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2212": "-",
    }
)


def check_notices(
    conn: sqlite3.Connection,
    *,
    entity_id: int,
    entry_ids: Sequence[int],
    template: str,
    bodies: Mapping[str, str],
    investors_path: Path,
    calls_path: Path,
) -> NoticeCheck:
    """Agree only when every notice matches the posted call and the call file."""
    _reject_answer_key(investors_path)
    _reject_answer_key(calls_path)
    reasons: list[str] = []
    wording_numbers = _DIGIT.findall(template)
    if wording_numbers:
        reasons.append(
            "The notice wording contains a number: " + ", ".join(wording_numbers) + "."
        )
    missing = [name for name in _REQUIRED if "{" + name + "}" not in template]
    if missing:
        reasons.append("The notice wording is missing a placeholder.")
    stripped = template
    for name in _TOKENS:
        stripped = stripped.replace("{" + name + "}", "")
    if "{" in stripped or "}" in stripped:
        reasons.append("The notice wording has an unexpected placeholder.")

    fund = conn.execute(
        "SELECT name, type, base_currency FROM entities WHERE id = ?",
        (entity_id,),
    ).fetchone()
    if fund is None or fund["type"] != "fund":
        reasons.append("The call does not belong to a fund on the ledger.")
        return NoticeCheck(False, tuple(reasons))

    fund_name = str(fund["name"])
    fund_currency = str(fund["base_currency"])
    posted, parse_problems = _posted_lines(conn, entity_id, entry_ids)
    reasons.extend(parse_problems)
    if not posted:
        if not parse_problems:
            reasons.append("The call has no posted investor amounts.")
        return NoticeCheck(False, tuple(reasons))

    notice_dates = {line["notice_date"] for line in posted}
    due_dates = {line["due_date"] for line in posted}
    if len(notice_dates) != 1 or len(due_dates) != 1:
        reasons.append("The posted entries do not share one notice date and due date.")
        return NoticeCheck(False, tuple(reasons))
    notice_date = notice_dates.pop()
    due_date = due_dates.pop()
    reasons.extend(_notice_period(conn, entity_id, notice_date, due_date))
    receiving = _receiving_account(conn, entity_id, notice_date)
    if receiving is None:
        reasons.append("The fund has no receiving bank account setting.")
        return NoticeCheck(False, tuple(reasons))
    if receiving["currency"] != fund_currency:
        reasons.append("The receiving account currency does not match the fund.")
        return NoticeCheck(False, tuple(reasons))

    banks = _bank_rows(investors_path, fund_name)
    call_rows, call_problems = _call_rows(
        calls_path, fund_name, fund_currency, due_date
    )
    reasons.extend(call_problems)
    seen: set[str] = set()
    for line in posted:
        investor_id = line["investor_id"]
        if investor_id in seen:
            reasons.append(f"{investor_id} is posted more than once.")
            continue
        seen.add(investor_id)
        reasons.extend(
            _one_notice(
                line,
                template,
                bodies.get(investor_id),
                banks.get(investor_id),
                call_rows.get(investor_id),
                fund_currency,
                receiving,
            )
        )
    extra = sorted(set(bodies) - seen)
    for investor_id in extra:
        reasons.append(f"{investor_id} has a notice but no posted amount.")
    if reasons:
        return NoticeCheck(False, tuple(reasons))
    return NoticeCheck(True, ())


def _one_notice(
    line: dict[str, str],
    template: str,
    body: str | None,
    bank: dict[str, str] | None,
    call_row: dict[str, str] | None,
    fund_currency: str,
    receiving: Mapping[str, str],
) -> list[str]:
    """Compare one filled letter with the figures this checker looked up."""
    investor_id = line["investor_id"]
    found: list[str] = []
    if line["currency"] != fund_currency:
        found.append(f"{investor_id} is posted in {line['currency']}, not {fund_currency}.")
    if bank is None:
        found.append(f"{investor_id} is not in the investor file.")
        return found
    if call_row is None:
        found.append(f"{investor_id} has no payment reference in the call file.")
        return found
    call_number = call_row["call_number"]
    if not call_number:
        found.append(f"{investor_id} has no call number in the call file.")
        return found
    reference = call_row["payment_reference"]
    file_amount = _money_text(call_row["amount_due"])
    posted_amount = _money_from_cents(int(line["amount_cents"]))
    if file_amount != posted_amount:
        found.append(
            f"{investor_id} posted amount {posted_amount} does not match "
            f"the call file amount {file_amount}."
        )
    if call_row["currency"] != fund_currency:
        found.append(f"{investor_id} call file currency is not {fund_currency}.")
    bank_details = _fund_bank_details(receiving)
    values = {
        "investor_name": line["investor_name"],
        "amount": posted_amount,
        "currency": fund_currency,
        "due_date": line["due_date"],
        "notice_date": line["notice_date"],
        "payment_reference": reference,
        "bank_details": bank_details,
    }
    expected = _letter(template, values, line["notice_date"], call_number)
    if body is None:
        found.append(f"{investor_id} has no notice.")
        return found
    header = f"Notice date: {line['notice_date']}\nCall number: {call_number}\n\n"
    if not body.startswith(header):
        found.append(
            f"{investor_id} notice does not show the notice date and call number at the top."
        )
    if body != expected:
        found.append(
            f"{investor_id} notice does not show that investor's amount, "
            "currency, due date, and payment reference."
        )
    investor_account = bank["bank_account"]
    if investor_account in body:
        found.append(
            f"{investor_id} notice shows the investor's own account {investor_account}."
        )
    if receiving["account_number"] not in body:
        found.append(
            f"{investor_id} notice does not show the fund account {receiving['account_number']}."
        )
    for label, token in (
        ("amount", posted_amount),
        ("currency", fund_currency),
        ("due date", line["due_date"]),
        ("payment reference", reference),
    ):
        if token not in body:
            found.append(f"{investor_id} notice does not show the {label} {token}.")
    extras = _other_numbers(body, values, call_number)
    if extras:
        found.append(
            f"{investor_id} notice contains a number that is not that investor's "
            "amount, due date, notice date, payment reference, or bank details: "
            + ", ".join(extras)
            + "."
        )
    return found


def _posted_lines(
    conn: sqlite3.Connection,
    entity_id: int,
    entry_ids: Sequence[int],
) -> tuple[list[dict[str, str]], list[str]]:
    """Read amount, currency, notice date, and due date from the posted entries."""
    lines: list[dict[str, str]] = []
    problems: list[str] = []
    for entry_id in entry_ids:
        row = conn.execute(
            """
            SELECT id, entity_id, entry_date, description
            FROM journal_entries
            WHERE id = ?
            """,
            (entry_id,),
        ).fetchone()
        if row is None:
            problems.append(f"Journal entry {entry_id} is not on the ledger.")
            continue
        if int(row["entity_id"]) != entity_id:
            problems.append(f"Journal entry {entry_id} belongs to another entity.")
            continue
        match = _DESCRIPTION.fullmatch(str(row["description"]))
        if match is None:
            problems.append(f"Journal entry {entry_id} is not a capital call posting.")
            continue
        investor_name = match.group(2).strip()
        investor_id = match.group(3)
        due_date = match.group(4)
        amounts = conn.execute(
            """
            SELECT accounts.name AS account_name, accounts.currency AS currency,
                   journal_lines.debit AS debit
            FROM journal_lines
            JOIN accounts ON accounts.id = journal_lines.account_id
            WHERE journal_lines.journal_entry_id = ?
              AND journal_lines.debit > 0
            """,
            (entry_id,),
        ).fetchall()
        receivable = [
            amount
            for amount in amounts
            if str(amount["account_name"]).endswith(_RECEIVABLE)
        ]
        if len(receivable) != 1:
            problems.append(f"Journal entry {entry_id} has no single call receivable.")
            continue
        account_name = str(receivable[0]["account_name"])
        account_investor = account_name[: -len(_RECEIVABLE)]
        if account_investor != investor_id:
            problems.append(
                f"Journal entry {entry_id} names {investor_id} but the "
                f"receivable is {account_name}."
            )
            continue
        lines.append(
            {
                "investor_id": investor_id,
                "investor_name": investor_name,
                "amount_cents": str(int(receivable[0]["debit"])),
                "currency": str(receivable[0]["currency"]),
                "notice_date": str(row["entry_date"]),
                "due_date": due_date,
            }
        )
    return lines, problems


def _notice_period(
    conn: sqlite3.Connection,
    entity_id: int,
    notice_date: str,
    due_date: str,
) -> list[str]:
    """The due date must fall on or after the fund's minimum business-day gap."""
    raw = setting_value(conn, entity_id, MINIMUM_NOTICE_BUSINESS_DAYS, notice_date)
    if raw is None:
        return ["The fund has no minimum notice period setting."]
    try:
        needed = int(raw)
    except ValueError:
        return ["The minimum notice period setting is not a whole number."]
    if needed < 0:
        return ["The minimum notice period setting is negative."]
    notice = date.fromisoformat(notice_date)
    due = date.fromisoformat(due_date)
    earliest = _weekdays_after(notice, needed)
    if due < earliest:
        return [
            f"Notice date {notice_date} is less than {needed} business days "
            f"before due date {due_date}."
        ]
    return []


def _weekdays_after(start: date, days: int) -> date:
    """The date that is `days` weekdays after start. Weekends are skipped."""
    cursor = start
    left = days
    while left > 0:
        cursor += timedelta(days=1)
        if cursor.weekday() < 5:
            left -= 1
    return cursor


def _bank_rows(path: Path, fund_name: str) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            if raw.get("fund_name") != fund_name:
                continue
            investor_id = require_text(raw.get("investor_id"), "investor_id")
            rows[investor_id] = {
                "bank_name": require_text(raw.get("bank_name"), "bank_name"),
                "bank_account": require_text(raw.get("bank_account"), "bank_account"),
                "bank_bic": require_text(raw.get("bank_bic"), "bank_bic"),
                "bank_country": require_text(raw.get("bank_country"), "bank_country"),
            }
    return rows


def _call_rows(
    path: Path,
    fund_name: str,
    currency: str,
    due_date: str,
) -> tuple[dict[str, dict[str, str]], list[str]]:
    rows: dict[str, dict[str, str]] = {}
    problems: list[str] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            if raw.get("fund_name") != fund_name:
                continue
            if raw.get("currency") != currency or raw.get("due_date") != due_date:
                continue
            investor_id = require_text(raw.get("investor_id"), "investor_id")
            if investor_id in rows:
                problems.append(f"{investor_id} has more than one call row on {due_date}.")
                continue
            rows[investor_id] = {
                "call_id": require_text(raw.get("call_id"), "call_id"),
                "call_number": require_text(raw.get("call_number"), "call_number"),
                "currency": require_text(raw.get("currency"), "currency"),
                "amount_due": require_text(raw.get("amount_due"), "amount_due"),
                "payment_reference": require_text(
                    raw.get("payment_reference"), "payment_reference"
                ),
            }
    return rows, problems


def _receiving_account(
    conn: sqlite3.Connection, entity_id: int, on_date: str
) -> dict[str, str] | None:
    """The fund's own receiving bank, read again from the fund settings."""
    stored = {
        "bank_name": setting_value(conn, entity_id, RECEIVING_BANK_NAME, on_date),
        "account_number": setting_value(conn, entity_id, RECEIVING_ACCOUNT_NUMBER, on_date),
        "bic": setting_value(conn, entity_id, RECEIVING_BANK_BIC, on_date),
        "currency": setting_value(conn, entity_id, RECEIVING_BANK_CURRENCY, on_date),
    }
    if any(value is None or not str(value).strip() for value in stored.values()):
        return None
    return {key: str(value).strip() for key, value in stored.items()}


def _fund_bank_details(account: Mapping[str, str]) -> str:
    return (
        f"{account['bank_name']}, account {account['account_number']}, "
        f"BIC {account['bic']}, {account['currency']}"
    )


def _fill(template: str, values: Mapping[str, str]) -> str:
    text = template
    for name in _TOKENS:
        text = text.replace("{" + name + "}", values[name])
    return text


def _letter(
    template: str,
    values: Mapping[str, str],
    notice_date: str,
    call_number: str,
) -> str:
    body = _plain(_fill(_plain(template), values))
    return f"Notice date: {notice_date}\nCall number: {call_number}\n\n{body}"


def _plain(text: str) -> str:
    """The same plain hyphen the letters are saved with."""
    return text.translate(_PLAIN)


def _other_numbers(body: str, values: Mapping[str, str], call_number: str) -> list[str]:
    """Digit groups that are not part of this investor's allowed figures.

    Every copy of an allowed figure is covered. A figure may be the amount
    (with thousands separators), the due date, the notice date, the payment
    reference, the fund bank details, or the call-number line. Longer figures
    are removed first so a short one cannot eat a hole in a longer one.
    """
    text = body
    numbered = {value for value in values.values() if value and _DIGIT.search(value)}
    numbered.add(f"Call number: {call_number}")
    for value in sorted(numbered, key=len, reverse=True):
        text = text.replace(value, "")
    return _DIGIT.findall(text)


def _money_from_cents(cents: int) -> str:
    """Units and cents with thousands separators, such as 600,000.00."""
    return f"{cents // 100:,}.{cents % 100:02d}"


def _money_text(value: str) -> str:
    whole, dot, frac = value.partition(".")
    if dot != "." or not whole.isdecimal() or len(frac) != 2 or not frac.isdecimal():
        raise ValueError(f"Amount {value} must be a number of units and cents.")
    return _money_from_cents(int(whole) * 100 + int(frac))


def _reject_answer_key(path: Path) -> None:
    if path.name == "answer_key.csv":
        raise RuntimeError("The notice agents must not read the answer key.")
