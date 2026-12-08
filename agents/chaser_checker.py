"""Check one chaser letter against the ledger.

The letter may repeat the digits that come from its filled-in figures:
the amounts, the due date, the call reference, and the receiving account.
Any other number is named and the letter is rejected. A letter is also
rejected when the figures do not match the ledger, when the receiving
account is missing, or when it uses a word that does not belong in a
reminder. The internal held-payment stage is one of those words.

This file does not read data/test/answer_key.csv. The chaser checker
must not read the answer key. There is no AI call.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from agents.arrears import ArrearsItem, arrears
from ledger.settings import (
    RECEIVING_ACCOUNT_NUMBER,
    RECEIVING_BANK_BIC,
    RECEIVING_BANK_CURRENCY,
    RECEIVING_BANK_NAME,
    setting_value,
)

PLACEHOLDERS = (
    "investor_name",
    "fund_name",
    "call_reference",
    "due_date",
    "amount_called",
    "amount_paid",
    "outstanding",
    "currency",
    "receiving_account",
)

BANNED_WORDS = (
    "interest",
    "penalty",
    "legal",
    "default",
    "hold",
    "held",
    "review",
    "sanctions",
    "compliance",
    "MLRO",
    "suspicious",
    "investigation",
)

INTERNAL_STAGE = "do_not_chase_payment_held"

_BANNED = re.compile(r"\b(" + "|".join(BANNED_WORDS) + r")\b", re.IGNORECASE)
_DIGIT = re.compile(r"\d+")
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


@dataclass(frozen=True)
class LetterCheck:
    """Whether one filled letter may be stored."""

    agrees: bool
    reasons: tuple[str, ...]


def check_letter(
    conn: sqlite3.Connection,
    entity_id: int,
    *,
    investor_id: str,
    call_reference: str,
    due_date: str,
    as_of_date: str,
    template: str,
    letter_text: str,
    calls_path: Path | None = None,
) -> LetterCheck:
    """Agree only when the letter matches this call on the ledger."""
    reasons: list[str] = []
    line = _line(
        conn,
        entity_id,
        investor_id=investor_id,
        call_reference=call_reference,
        due_date=due_date,
        as_of_date=as_of_date,
        calls_path=calls_path,
    )
    if line is None:
        reasons.append("The ledger has no outstanding call for this letter.")
        return LetterCheck(False, tuple(reasons))
    account = receiving_account(conn, entity_id, as_of_date)
    fund_name = _fund_name(conn, entity_id)
    values = letter_values(line, fund_name, account or "")
    expected = fill_letter(template, values)
    body = _plain(letter_text)
    if account is None or account not in body:
        reasons.append("The letter does not include the receiving account.")
    elif setting_value(conn, entity_id, RECEIVING_ACCOUNT_NUMBER, as_of_date) not in body:
        reasons.append("The letter does not include the receiving account.")
    if body != expected:
        reasons.append("The filled figures do not match the ledger.")
    extras = _other_numbers(body, values)
    if extras:
        reasons.append(
            "The letter contains a number that is not from the filled-in figures: "
            + ", ".join(extras)
        )
    banned = _banned_words(body)
    if banned:
        reasons.append(
            "The letter contains a word that must not appear: " + ", ".join(banned)
        )
    if INTERNAL_STAGE in body.casefold():
        reasons.append("The letter contains an internal stage name.")
    return LetterCheck(not reasons, tuple(reasons))


def fill_letter(template: str, values: Mapping[str, str]) -> str:
    """Replace placeholders. Figures are supplied by the caller, not the model."""
    text = _plain(template)
    for name in PLACEHOLDERS:
        text = text.replace("{" + name + "}", values.get(name, ""))
    return _plain(text)


def letter_values(line: ArrearsItem, fund_name: str, receiving: str) -> dict[str, str]:
    """The figures a letter is allowed to show for this call."""
    return {
        "investor_name": line.investor_name,
        "fund_name": fund_name,
        "call_reference": line.call_reference,
        "due_date": line.due_date,
        "amount_called": money_from_cents(line.amount_called_cents),
        "amount_paid": money_from_cents(line.amount_paid_cents),
        "outstanding": money_from_cents(line.outstanding_cents),
        "currency": line.currency,
        "receiving_account": receiving,
    }


def receiving_account(conn: sqlite3.Connection, entity_id: int, on_date: str) -> str | None:
    """The fund's own receiving account, read from the fund settings."""
    stored = {
        "bank_name": setting_value(conn, entity_id, RECEIVING_BANK_NAME, on_date),
        "account_number": setting_value(conn, entity_id, RECEIVING_ACCOUNT_NUMBER, on_date),
        "bic": setting_value(conn, entity_id, RECEIVING_BANK_BIC, on_date),
        "currency": setting_value(conn, entity_id, RECEIVING_BANK_CURRENCY, on_date),
    }
    if any(value is None or not str(value).strip() for value in stored.values()):
        return None
    return (
        f"{str(stored['bank_name']).strip()}, account {str(stored['account_number']).strip()}, "
        f"BIC {str(stored['bic']).strip()}, {str(stored['currency']).strip()}"
    )


def money_from_cents(cents: int) -> str:
    """Units and cents with thousands separators, such as 600,000.00."""
    sign = "-" if cents < 0 else ""
    amount = abs(cents)
    return f"{sign}{amount // 100:,}.{amount % 100:02d}"


def _other_numbers(body: str, values: Mapping[str, str]) -> list[str]:
    """Digit groups that are not part of this letter's allowed figures.

    Every copy of an allowed figure is covered. Longer figures are removed
    first so a short one cannot eat a hole in a longer one.
    """
    text = body
    numbered = {value for value in values.values() if value and _DIGIT.search(value)}
    for value in sorted(numbered, key=len, reverse=True):
        text = text.replace(value, "")
    seen: list[str] = []
    for number in _DIGIT.findall(text):
        if number not in seen:
            seen.append(number)
    return seen


def _banned_words(body: str) -> list[str]:
    seen: list[str] = []
    for match in _BANNED.finditer(body):
        word = match.group(1).casefold()
        if word not in seen:
            seen.append(word)
    return seen


def _line(
    conn: sqlite3.Connection,
    entity_id: int,
    *,
    investor_id: str,
    call_reference: str,
    due_date: str,
    as_of_date: str,
    calls_path: Path | None,
) -> ArrearsItem | None:
    for item in arrears(conn, entity_id, as_of_date, calls_path=calls_path):
        if (
            item.investor_id == investor_id
            and item.call_reference == call_reference
            and item.due_date == due_date
        ):
            return item
    return None


def _fund_name(conn: sqlite3.Connection, entity_id: int) -> str:
    row = conn.execute("SELECT name FROM entities WHERE id = ?", (entity_id,)).fetchone()
    if row is None:
        raise RuntimeError(f"No entity with id {entity_id}.")
    return str(row["name"])


def _plain(text: str) -> str:
    return text.translate(_PLAIN)
