"""Post cash to suspense, then match it to posted capital calls.

Every incoming payment is booked at once: debit bank, credit cash suspense.
Cash received is a fact even when the payer is still unknown. The payment
is then matched by exact payment reference to a posted capital call.

A matched payment that passes every check moves from suspense to the
investor: debit cash suspense, credit capital call receivable. A short
payment applies what arrived and leaves the rest outstanding. An overpayment
is one entry: debit cash suspense for the full payment, credit the capital
call receivable for the amount due, and credit the investor's overpayment
payable for the excess. A late payment is applied and marked late. An
unmatched payment stays in suspense. A payment that fails a check is held
and stays entirely in suspense.

This file does not read data/test/answer_key.csv. There is no AI call.
"""

from __future__ import annotations

import csv
import re
import sqlite3
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from agents.payment_checks import CheckResult, SanctionEntry, check_payment, load_sanctions
from agents.statement_reader import BankStatement, StatementPayment, read_statement
from ledger.exceptions import OPERATIONS, record_exception
from ledger.journal import JournalLine, create_account, post_entry
from ledger.proof import record_proof
from ledger.settings import RECEIVING_ACCOUNT_NUMBER, setting_value

_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CALLS_PATH = _ROOT / "data" / "test" / "calls.csv"
DEFAULT_SANCTIONS_PATH = _ROOT / "data" / "test" / "sanctions_list.csv"

BANK_ACCOUNT = "Bank"
SUSPENSE_ACCOUNT = "Cash suspense"
_RECEIVABLE = " capital call receivable"
_PAYABLE = " overpayment payable"
_CALL = re.compile(
    r"^Capital call (.*) for (.*) \(([A-Za-z0-9-]+)\), due (\d{4}-\d{2}-\d{2})(?:, call (\d+))?$"
)
_APPLY = re.compile(
    r"^Apply (\S+) to ([A-Za-z0-9-]+) capital call due (\d{4}-\d{2}-\d{2})$"
)

OUTCOMES = ("paid_in_full", "short", "over", "late", "unmatched", "held")


@dataclass(frozen=True)
class PostedCall:
    """One capital call already on the fund's books."""

    investor_id: str
    investor_name: str
    due_date: str
    amount_cents: int
    outstanding_cents: int


@dataclass(frozen=True)
class PaymentOutcome:
    """What happened to one incoming payment."""

    entry_ref: str
    reference: str
    amount_cents: int
    currency: str
    value_date: str
    outcome: str
    investor_id: str | None
    applied_cents: int
    suspense_cents: int
    late: bool
    exception_ids: tuple[int, ...]
    proof_ids: tuple[int, ...]
    receipt_entry_id: int
    apply_entry_id: int | None


@dataclass(frozen=True)
class CashRunResult:
    """The payments posted from one statement."""

    fund_name: str
    entity_id: int
    currency: str
    outcomes: tuple[PaymentOutcome, ...]
    proof_ids: tuple[int, ...]


def process_statement(
    conn: sqlite3.Connection,
    statement_path: Path,
    *,
    calls_path: Path | None = None,
    sanctions_path: Path | None = None,
) -> CashRunResult:
    """Book a statement to suspense, match it, and apply what passes the checks."""
    statement_file = Path(statement_path)
    calls_file = DEFAULT_CALLS_PATH if calls_path is None else Path(calls_path)
    sanctions_file = DEFAULT_SANCTIONS_PATH if sanctions_path is None else Path(sanctions_path)
    _reject_answer_key(statement_file)
    _reject_answer_key(calls_file)
    _reject_answer_key(sanctions_file)

    statement = read_statement(statement_file)
    entity_id, fund_name, currency = _fund(conn, statement)
    sanctions = load_sanctions(sanctions_file)
    by_reference, outstanding = _index(
        _posted_calls(conn, entity_id),
        _references(calls_file, fund_name),
    )
    incoming = [payment for payment in statement.payments if payment.direction == "incoming"]
    _require_clean_batch(incoming, currency, fund_name)

    outcomes: list[PaymentOutcome] = []
    proof_ids: list[int] = []
    for payment in incoming:
        if _receipt_exists(conn, entity_id, payment.entry_ref):
            continue
        outcome = _process_payment(
            conn,
            entity_id=entity_id,
            currency=currency,
            payment=payment,
            by_reference=by_reference,
            outstanding=outstanding,
            sanctions=sanctions,
        )
        outcomes.append(outcome)
        proof_ids.extend(outcome.proof_ids)
    return CashRunResult(
        fund_name=fund_name,
        entity_id=entity_id,
        currency=currency,
        outcomes=tuple(outcomes),
        proof_ids=tuple(proof_ids),
    )


def _process_payment(
    conn: sqlite3.Connection,
    *,
    entity_id: int,
    currency: str,
    payment: StatementPayment,
    by_reference: dict[str, PostedCall],
    outstanding: dict[tuple[str, str], int],
    sanctions: tuple[SanctionEntry, ...],
) -> PaymentOutcome:
    """Post the receipt first, then check, then apply only what is allowed."""
    task_id = f"cash-{payment.entry_ref}"
    proof_ids: list[int] = []
    # Cash on the statement is booked before anyone decides who it belongs to.
    receipt_id = _post_receipt(conn, entity_id, currency, payment)
    proof_ids.append(
        _proof(
            conn,
            task_id=task_id,
            agent_name="cash-matcher",
            task_type="cash_receipt",
            inputs={
                "entry_ref": payment.entry_ref,
                "amount_cents": payment.amount_cents,
                "currency": payment.currency,
                "value_date": payment.value_date,
                "payer_name": payment.payer_name,
                "reference": payment.reference,
            },
            checks_run=["posted to cash suspense"],
            result="posted_to_suspense",
        )
    )

    call = by_reference.get(payment.reference)
    investor_id = None if call is None else call.investor_id
    investor_name = None if call is None else call.investor_name
    still_due = 0 if call is None else outstanding[(call.investor_id, call.due_date)]
    checks = check_payment(
        conn,
        entity_id=entity_id,
        on_date=payment.value_date,
        direction=payment.direction,
        payer_name=payment.payer_name,
        payer_country=payment.payer_country,
        bank_name=payment.payer_bank_name,
        bank_country=payment.payer_bank_country,
        payment_method=payment.payment_method,
        investor_name=investor_name,
        sanctions=sanctions,
    )
    for check in checks:
        proof_ids.append(
            _proof(
                conn,
                task_id=task_id,
                agent_name="payment-checks",
                task_type="payment_check",
                inputs={
                    "entry_ref": payment.entry_ref,
                    "check": check.name,
                    "investor_id": investor_id,
                },
                checks_run=[check.name, check.reason],
                result=check.status,
            )
        )

    days_late = 0 if call is None else _days_late(payment.value_date, call.due_date)
    outcome, apply_cents = _decide(payment.amount_cents, still_due, days_late, call, checks)
    # The excess of an overpayment leaves suspense with the amount due. It is
    # credited to the investor's overpayment payable in that same entry.
    suspense_cents = 0 if outcome == "over" else payment.amount_cents - apply_cents
    apply_id = None
    if call is not None and (apply_cents > 0 or outcome == "over"):
        apply_id = _post_apply(
            conn,
            entity_id,
            currency,
            payment.entry_ref,
            call.investor_id,
            call.due_date,
            apply_cents,
            payment.value_date,
            payment.amount_cents,
        )
        if apply_cents > 0:
            outstanding[(call.investor_id, call.due_date)] = still_due - apply_cents

    exception_ids = _exceptions(
        conn,
        entity_id=entity_id,
        payment=payment,
        call=call,
        currency=currency,
        still_due=still_due,
        apply_cents=apply_cents,
        days_late=days_late,
        outcome=outcome,
        checks=checks,
    )
    accepted_late = apply_cents > 0 and days_late > 0
    proof_ids.append(
        _proof(
            conn,
            task_id=task_id,
            agent_name="cash-matcher",
            task_type="cash_match",
            inputs={
                "entry_ref": payment.entry_ref,
                "reference": payment.reference,
                "investor_id": investor_id,
                "applied_cents": apply_cents,
                "suspense_cents": suspense_cents,
                "outcome": outcome,
            },
            checks_run=[f"{check.name}: {check.status}" for check in checks],
            result=outcome,
        )
    )
    return PaymentOutcome(
        entry_ref=payment.entry_ref,
        reference=payment.reference,
        amount_cents=payment.amount_cents,
        currency=payment.currency,
        value_date=payment.value_date,
        outcome=outcome,
        investor_id=investor_id,
        applied_cents=apply_cents,
        suspense_cents=suspense_cents,
        late=accepted_late,
        exception_ids=tuple(exception_ids),
        proof_ids=tuple(proof_ids),
        receipt_entry_id=receipt_id,
        apply_entry_id=apply_id,
    )


def _decide(
    amount: int,
    still_due: int,
    days_late: int,
    call: PostedCall | None,
    checks: tuple[CheckResult, ...],
) -> tuple[str, int]:
    """Choose the outcome and how many cents are applied to the receivable."""
    if call is None:
        return "unmatched", 0
    if any(check.status == "fail" for check in checks):
        return "held", 0
    if amount > still_due:
        return "over", still_due
    if amount < still_due:
        return "short", amount
    if days_late > 0:
        return "late", amount
    return "paid_in_full", amount


def _exceptions(
    conn: sqlite3.Connection,
    *,
    entity_id: int,
    payment: StatementPayment,
    call: PostedCall | None,
    currency: str,
    still_due: int,
    apply_cents: int,
    days_late: int,
    outcome: str,
    checks: tuple[CheckResult, ...],
) -> list[int]:
    investor_id = None if call is None else call.investor_id
    exception_ids: list[int] = []
    for check in checks:
        if check.status != "fail":
            continue
        if not check.exception_type or not check.owner:
            raise RuntimeError("A failed check must name an exception and an owner.")
        exception_ids.append(
            _open(
                conn,
                entity_id=entity_id,
                exception_type=check.exception_type,
                investor_id=investor_id,
                payment_ref=payment.entry_ref,
                reason=check.reason,
                owner=check.owner,
            )
        )
    if outcome == "unmatched":
        shown = payment.reference or "(blank)"
        exception_ids.append(
            _open(
                conn,
                entity_id=entity_id,
                exception_type="unmatched",
                investor_id=None,
                payment_ref=payment.entry_ref,
                reason=(
                    f"Payment reference {shown} does not match a posted capital call. "
                    "Held for manual matching. The cash stays in suspense."
                ),
                owner=OPERATIONS,
            )
        )
    elif outcome == "short":
        shortfall = still_due - apply_cents
        exception_ids.append(
            _open(
                conn,
                entity_id=entity_id,
                exception_type="short_payment",
                investor_id=investor_id,
                payment_ref=payment.entry_ref,
                reason=(
                    f"Payment of {_money(apply_cents)} {currency} is short of the "
                    f"{_money(still_due)} {currency} still due. The amount received was applied. "
                    f"The shortfall of {_money(shortfall)} {currency} stays outstanding."
                ),
                owner=OPERATIONS,
            )
        )
    elif outcome == "over":
        if call is None:
            raise RuntimeError("An overpayment has to match a capital call.")
        excess = payment.amount_cents - apply_cents
        exception_ids.append(
            _open(
                conn,
                entity_id=entity_id,
                exception_type="overpayment",
                investor_id=call.investor_id,
                payment_ref=payment.entry_ref,
                reason=(
                    f"Payment exceeds the amount due by {_money(excess)} {currency}. "
                    "The amount due was applied. The excess was moved to "
                    f"{call.investor_id} overpayment payable pending a refund or "
                    "carry-forward decision."
                ),
                owner=OPERATIONS,
            )
        )
    if apply_cents > 0 and days_late > 0 and call is not None:
        if days_late >= 30:
            follow_up = "Chase the investor."
        else:
            follow_up = "Marked late."
        exception_ids.append(
            _open(
                conn,
                entity_id=entity_id,
                exception_type="late",
                investor_id=investor_id,
                payment_ref=payment.entry_ref,
                reason=(
                    f"Value date {payment.value_date} is {days_late} days after the due date "
                    f"{call.due_date}. {follow_up}"
                ),
                owner=OPERATIONS,
            )
        )
    return exception_ids


def _open(
    conn: sqlite3.Connection,
    *,
    entity_id: int,
    exception_type: str,
    investor_id: str | None,
    payment_ref: str,
    reason: str,
    owner: str,
) -> int:
    return record_exception(
        conn,
        exception_type=exception_type,
        entity_id=entity_id,
        investor_id=investor_id,
        payment_ref=payment_ref,
        reason=reason,
        owner=owner,
        status="open",
    )


def _post_receipt(
    conn: sqlite3.Connection,
    entity_id: int,
    currency: str,
    payment: StatementPayment,
) -> int:
    bank = _account(conn, entity_id, BANK_ACCOUNT, currency)
    suspense = _account(conn, entity_id, SUSPENSE_ACCOUNT, currency)
    return post_entry(
        conn,
        entity_id=entity_id,
        entry_date=payment.value_date,
        description=(
            f"Cash received {payment.entry_ref} from {payment.payer_name} "
            f"on {payment.value_date}"
        ),
        made_by="cash-matcher",
        lines=[
            JournalLine(account_id=bank, debit=payment.amount_cents, credit=0),
            JournalLine(account_id=suspense, debit=0, credit=payment.amount_cents),
        ],
    )


def _post_apply(
    conn: sqlite3.Connection,
    entity_id: int,
    currency: str,
    entry_ref: str,
    investor_id: str,
    due_date: str,
    amount_cents: int,
    value_date: str,
    payment_cents: int,
) -> int:
    """Apply one payment. An overpayment also credits the excess to a payable.

    amount_cents is the portion credited to the capital call receivable.
    payment_cents is the whole receipt. When the receipt is larger, the
    excess is credited to the investor's overpayment payable and cash
    suspense is debited for the full receipt. A short, late, or exact
    payment still debits suspense and credits the receivable for the
    amount received.
    """
    if payment_cents <= 0:
        raise RuntimeError(f"{entry_ref} has nothing to apply.")
    if amount_cents < 0 or amount_cents > payment_cents:
        raise RuntimeError(
            f"{entry_ref} cannot apply {_money(amount_cents)} {currency} "
            f"from a {_money(payment_cents)} {currency} payment."
        )
    excess = payment_cents - amount_cents
    suspense = _account(conn, entity_id, SUSPENSE_ACCOUNT, currency)
    lines = [JournalLine(account_id=suspense, debit=payment_cents, credit=0)]
    if amount_cents > 0:
        receivable = _account(conn, entity_id, f"{investor_id}{_RECEIVABLE}", currency)
        lines.append(JournalLine(account_id=receivable, debit=0, credit=amount_cents))
    if excess > 0:
        payable = _account(conn, entity_id, f"{investor_id}{_PAYABLE}", currency)
        lines.append(JournalLine(account_id=payable, debit=0, credit=excess))
    return post_entry(
        conn,
        entity_id=entity_id,
        entry_date=value_date,
        description=f"Apply {entry_ref} to {investor_id} capital call due {due_date}",
        made_by="cash-matcher",
        lines=lines,
    )


def _fund(conn: sqlite3.Connection, statement: BankStatement) -> tuple[int, str, str]:
    row = conn.execute(
        "SELECT id, type, base_currency FROM entities WHERE name = ?",
        (statement.account_name,),
    ).fetchone()
    if row is None or row["type"] != "fund":
        raise RuntimeError(
            f"{statement.account_name} is not a fund on the ledger, so the statement was not posted."
        )
    if row["base_currency"] != statement.currency:
        raise RuntimeError(
            f"{statement.account_name} is {row['base_currency']}, "
            f"but the statement is {statement.currency}."
        )
    entity_id = int(row["id"])
    on_date = statement.payments[0].value_date if statement.payments else "2026-12-31"
    configured = setting_value(conn, entity_id, RECEIVING_ACCOUNT_NUMBER, on_date)
    if configured is not None and configured != statement.account_id:
        raise RuntimeError(
            f"Statement account {statement.account_id} is not the receiving account {configured}."
        )
    return entity_id, statement.account_name, statement.currency


def _posted_calls(conn: sqlite3.Connection, entity_id: int) -> list[PostedCall]:
    rows = conn.execute(
        """
        SELECT journal_entries.id AS entry_id,
               journal_entries.description AS description,
               accounts.name AS account_name,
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
                "amount_cents": int(row["debit"]),
            }
        else:
            slot["amount_cents"] = int(slot["amount_cents"]) + int(row["debit"])
    applied = _applied_amounts(conn, entity_id)
    calls: list[PostedCall] = []
    for key, slot in grouped.items():
        amount = int(slot["amount_cents"])
        remaining = amount - applied.get(key, 0)
        if remaining < 0:
            remaining = 0
        calls.append(
            PostedCall(
                investor_id=str(slot["investor_id"]),
                investor_name=str(slot["investor_name"]),
                due_date=str(slot["due_date"]),
                amount_cents=amount,
                outstanding_cents=remaining,
            )
        )
    return calls


def _applied_amounts(conn: sqlite3.Connection, entity_id: int) -> dict[tuple[str, str], int]:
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
    for row in rows:
        match = _APPLY.fullmatch(str(row["description"]))
        if match is None:
            continue
        key = (match.group(2), match.group(3))
        totals[key] = totals.get(key, 0) + int(row["credit"])
    return totals


def _references(path: Path, fund_name: str) -> dict[tuple[str, str], str]:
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


def _index(
    posted: list[PostedCall],
    references: dict[tuple[str, str], str],
) -> tuple[dict[str, PostedCall], dict[tuple[str, str], int]]:
    by_reference: dict[str, PostedCall] = {}
    outstanding: dict[tuple[str, str], int] = {}
    for call in posted:
        reference = references.get((call.investor_id, call.due_date))
        if reference is None:
            continue
        if reference in by_reference:
            raise RuntimeError(
                f"Payment reference {reference} matches more than one posted call."
            )
        by_reference[reference] = call
        outstanding[(call.investor_id, call.due_date)] = call.outstanding_cents
    return by_reference, outstanding


def _require_clean_batch(payments: list[StatementPayment], currency: str, fund_name: str) -> None:
    seen: set[str] = set()
    for payment in payments:
        if payment.currency != currency:
            raise RuntimeError(
                f"{payment.entry_ref} is in {payment.currency}, but {fund_name} is {currency}."
            )
        if payment.entry_ref in seen:
            raise RuntimeError(f"Duplicate payment {payment.entry_ref} in the statement.")
        seen.add(payment.entry_ref)


def _receipt_exists(conn: sqlite3.Connection, entity_id: int, entry_ref: str) -> bool:
    prefix = f"Cash received {entry_ref} from "
    row = conn.execute(
        """
        SELECT id FROM journal_entries
        WHERE entity_id = ? AND substr(description, 1, ?) = ?
        LIMIT 1
        """,
        (entity_id, len(prefix), prefix),
    ).fetchone()
    return row is not None


def _account(conn: sqlite3.Connection, entity_id: int, name: str, currency: str) -> int:
    row = conn.execute(
        "SELECT id, currency FROM accounts WHERE entity_id = ? AND name = ?",
        (entity_id, name),
    ).fetchone()
    if row is None:
        return create_account(conn, name, entity_id=entity_id, currency=currency)
    if row["currency"] != currency:
        raise RuntimeError(f"Account {name} is in {row['currency']}, not {currency}.")
    return int(row["id"])


def _days_late(value_date: str, due_date: str) -> int:
    return (date.fromisoformat(value_date) - date.fromisoformat(due_date)).days


def _money(cents: int) -> str:
    return f"{cents // 100}.{cents % 100:02d}"


def _proof(
    conn: sqlite3.Connection,
    *,
    task_id: str,
    agent_name: str,
    task_type: str,
    inputs: dict[str, object],
    checks_run: list[str],
    result: str,
) -> int:
    return record_proof(
        conn,
        task_id=task_id,
        agent_name=agent_name,
        task_type=task_type,
        inputs=inputs,
        checks_run=checks_run,
        result=result,
        ai_model="none",
        approver=None,
    )


def _reject_answer_key(path: Path) -> None:
    if path.name == "answer_key.csv":
        raise RuntimeError("The cash agents must not read the answer key.")
