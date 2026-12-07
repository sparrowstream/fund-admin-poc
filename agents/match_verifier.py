"""Check an AI match proposal with plain code.

Nothing here calls a model. A proposal is accepted only when every check
passes, and the outstanding amount is read from the ledger at the moment
of the check.

This file does not read data/test/answer_key.csv. The match verifier must
not read the answer key. There is no AI call.
"""

from __future__ import annotations

import csv
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from agents.cash_matcher import _posted_calls, _references

_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INVESTORS_PATH = _ROOT / "data" / "test" / "investors.csv"
DEFAULT_CALLS_PATH = _ROOT / "data" / "test" / "calls.csv"


@dataclass(frozen=True)
class UnmatchedPayment:
    """One unmatched receipt still sitting in cash suspense."""

    entry_ref: str
    amount_cents: int
    currency: str
    value_date: str
    payer_name: str
    payer_country: str
    payer_bank_name: str
    payer_bank_country: str
    payment_method: str
    reference: str
    exception_id: int


@dataclass(frozen=True)
class OpenCall:
    """One capital call that still has an amount outstanding."""

    investor_id: str
    investor_name: str
    call_reference: str
    outstanding_cents: int
    due_date: str
    currency: str


@dataclass(frozen=True)
class CheckResult:
    """One plain-code check."""

    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class VerifiedCall:
    """The call a proposal pointed at, after the ledger was re-read."""

    investor_id: str
    investor_name: str
    call_reference: str
    due_date: str
    outstanding_cents: int


@dataclass(frozen=True)
class Verification:
    """Pass only when every check passed."""

    passed: bool
    checks: tuple[CheckResult, ...]
    call: VerifiedCall | None


def load_open_calls(
    conn: sqlite3.Connection,
    entity_id: int,
    *,
    investors_path: Path | None = None,
    calls_path: Path | None = None,
) -> tuple[OpenCall, ...]:
    """Open calls for this fund, with registered names and call references."""
    investors_file = DEFAULT_INVESTORS_PATH if investors_path is None else Path(investors_path)
    calls_file = DEFAULT_CALLS_PATH if calls_path is None else Path(calls_path)
    _reject_answer_key(investors_file)
    _reject_answer_key(calls_file)
    fund_name, currency = _fund(conn, entity_id)
    names = _investor_names(investors_file, fund_name)
    references = _references(calls_file, fund_name)
    calls: list[OpenCall] = []
    for posted in _posted_calls(conn, entity_id):
        if posted.outstanding_cents <= 0:
            continue
        reference = references.get((posted.investor_id, posted.due_date))
        registered = names.get(posted.investor_id)
        if reference is None or registered is None:
            continue
        calls.append(
            OpenCall(
                investor_id=posted.investor_id,
                investor_name=registered,
                call_reference=reference,
                outstanding_cents=posted.outstanding_cents,
                due_date=posted.due_date,
                currency=currency,
            )
        )
    calls.sort(key=lambda call: (call.due_date, call.investor_id, call.call_reference))
    return tuple(calls)


def verify_match(
    conn: sqlite3.Connection,
    entity_id: int,
    payment: UnmatchedPayment,
    *,
    investor_id: str | None,
    call_reference: str | None,
    investors_path: Path | None = None,
    calls_path: Path | None = None,
) -> Verification:
    """Re-read the ledger and accept the proposal only when every check passes."""
    if not investor_id or not call_reference:
        return Verification(
            False,
            (
                CheckResult(
                    name="proposal",
                    passed=False,
                    detail="No proposal was returned.",
                ),
            ),
            None,
        )
    investors_file = DEFAULT_INVESTORS_PATH if investors_path is None else Path(investors_path)
    calls_file = DEFAULT_CALLS_PATH if calls_path is None else Path(calls_path)
    _reject_answer_key(investors_file)
    _reject_answer_key(calls_file)
    fund_name, fund_currency = _fund(conn, entity_id)
    names = _investor_names(investors_file, fund_name)
    located = _calls_by_reference(calls_file, fund_name).get(call_reference)
    outstanding = None
    due_date = None
    if located is not None:
        due_date = located[1]
        outstanding = _outstanding(conn, entity_id, located[0], located[1])

    investor_ok = investor_id in names
    call_ok = (
        located is not None
        and located[0] == investor_id
        and outstanding is not None
        and outstanding > 0
    )
    currency_ok = payment.currency == fund_currency
    amount_ok = outstanding is not None and payment.amount_cents == outstanding
    registered = names.get(investor_id)
    payer_ok = registered is not None and _same_name(payment.payer_name, registered)

    checks = (
        CheckResult(
            name="investor",
            passed=investor_ok,
            detail=(
                f"Investor {investor_id} is in this fund."
                if investor_ok
                else f"Investor {investor_id} is not in this fund."
            ),
        ),
        CheckResult(
            name="call_reference",
            passed=call_ok,
            detail=(
                f"Call reference {call_reference} is an open call for {investor_id}."
                if call_ok
                else f"Call reference {call_reference} is not an open call for {investor_id}."
            ),
        ),
        CheckResult(
            name="currency",
            passed=currency_ok,
            detail=(
                f"Payment currency {payment.currency} matches the fund currency."
                if currency_ok
                else (
                    f"Payment currency {payment.currency} is not the fund currency "
                    f"{fund_currency}."
                )
            ),
        ),
        CheckResult(
            name="amount",
            passed=amount_ok,
            detail=_amount_detail(payment.amount_cents, outstanding),
        ),
        CheckResult(
            name="payer_name",
            passed=payer_ok,
            detail=_payer_detail(payment.payer_name, registered),
        ),
    )
    passed = all(check.passed for check in checks)
    verified = None
    if passed and due_date is not None and outstanding is not None and registered is not None:
        verified = VerifiedCall(
            investor_id=investor_id,
            investor_name=registered,
            call_reference=call_reference,
            due_date=due_date,
            outstanding_cents=outstanding,
        )
    return Verification(passed, checks, verified)


def _amount_detail(payment_cents: int, outstanding: int | None) -> str:
    if outstanding is None:
        return "The outstanding amount was not on the ledger."
    paid = _money(payment_cents)
    due = _money(outstanding)
    if payment_cents == outstanding:
        return f"Payment amount {paid} equals the outstanding amount {due}."
    return f"Payment amount {paid} does not equal the outstanding amount {due}."


def _payer_detail(payer_name: str, registered: str | None) -> str:
    if registered is None:
        return "The investor has no registered name on this fund."
    if _same_name(payer_name, registered):
        return f"Payer name matches the registered name {registered}."
    return f"Payer name {payer_name} does not equal the registered name {registered}."


def _outstanding(
    conn: sqlite3.Connection,
    entity_id: int,
    investor_id: str,
    due_date: str,
) -> int | None:
    """The amount still open on this call, read from the ledger now."""
    for posted in _posted_calls(conn, entity_id):
        if posted.investor_id == investor_id and posted.due_date == due_date:
            return posted.outstanding_cents
    return None


def _calls_by_reference(path: Path, fund_name: str) -> dict[str, tuple[str, str]]:
    found: dict[str, tuple[str, str]] = {}
    for key, reference in _references(path, fund_name).items():
        previous = found.get(reference)
        if previous is not None and previous != key:
            raise RuntimeError(f"Payment reference {reference} matches more than one call.")
        found[reference] = key
    return found


def _investor_names(path: Path, fund_name: str) -> dict[str, str]:
    names: dict[str, str] = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for raw in csv.DictReader(handle):
            if str(raw.get("fund_name") or "").strip() != fund_name:
                continue
            investor_id = str(raw.get("investor_id") or "").strip()
            name = str(raw.get("name") or "").strip()
            if not investor_id or not name:
                continue
            names[investor_id] = name
    return names


def _fund(conn: sqlite3.Connection, entity_id: int) -> tuple[str, str]:
    row = conn.execute(
        "SELECT name, type, base_currency FROM entities WHERE id = ?",
        (entity_id,),
    ).fetchone()
    if row is None or row["type"] != "fund":
        raise RuntimeError(f"Entity {entity_id} is not a fund on the ledger.")
    return str(row["name"]), str(row["base_currency"])


def _same_name(left: str, right: str) -> bool:
    """True when the names match after trimming spaces and ignoring case."""
    return " ".join(left.split()).casefold() == " ".join(right.split()).casefold()


def _money(cents: int) -> str:
    return f"{cents // 100}.{cents % 100:02d}"


def _reject_answer_key(path: Path) -> None:
    if path.name == "answer_key.csv":
        raise RuntimeError("The match agents must not read the answer key.")
