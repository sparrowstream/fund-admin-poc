"""Apply an unmatched payment only after an AI proposal passes plain-code checks.

Payments are handled one at a time. A verified payment is posted before the
next payment is checked, so a second proposal for a call that was just paid
fails the exact-amount check. The same payment is never applied twice.

This file does not read data/test/answer_key.csv. The AI matcher must not
read the answer key.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

from agents.cash_matcher import SUSPENSE_ACCOUNT, _RECEIVABLE, _account
from agents.match_proposer import MatchProposal, build_prompt, propose_match
from agents.match_verifier import (
    DEFAULT_CALLS_PATH,
    DEFAULT_INVESTORS_PATH,
    UnmatchedPayment,
    Verification,
    load_open_calls,
    verify_match,
)
from agents.payment_checks import check_payment, load_sanctions
from agents.statement_reader import StatementPayment, read_statement
from ledger.exceptions import OPERATIONS, open_exceptions, record_exception
from ledger.journal import JournalLine, post_entry
from ledger.proof import record_proof

_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SANCTIONS_PATH = _ROOT / "data" / "test" / "sanctions_list.csv"
DEFAULT_STATEMENTS = (
    _ROOT / "data" / "test" / "camt053_USD.xml",
    _ROOT / "data" / "test" / "camt053_GBP.xml",
)
_RECEIPT = re.compile(r"^Cash received (\S+) from (.+) on (\d{4}-\d{2}-\d{2})$")


@dataclass(frozen=True)
class MatchAttempt:
    """What happened to one unmatched payment."""

    entry_ref: str
    investor_id: str | None
    call_reference: str | None
    verified: bool
    applied: bool
    held: bool
    late: bool
    model: str
    proof_id: int
    detail: str


def run_ai_matching(
    conn: sqlite3.Connection,
    entity_id: int,
    *,
    investors_path: Path | None = None,
    calls_path: Path | None = None,
    statement_paths: Sequence[Path] | None = None,
    sanctions_path: Path | None = None,
) -> tuple[MatchAttempt, ...]:
    """Propose, verify, and post unmatched suspense payments one at a time."""
    investors_file = DEFAULT_INVESTORS_PATH if investors_path is None else Path(investors_path)
    calls_file = DEFAULT_CALLS_PATH if calls_path is None else Path(calls_path)
    sanctions_file = DEFAULT_SANCTIONS_PATH if sanctions_path is None else Path(sanctions_path)
    statements = DEFAULT_STATEMENTS if statement_paths is None else tuple(Path(path) for path in statement_paths)
    for path in (investors_file, calls_file, sanctions_file, *statements):
        _reject_answer_key(path)
    _require_fund(conn, entity_id)
    by_ref = _statement_payments(statements)
    sanctions = load_sanctions(sanctions_file)
    attempts: list[MatchAttempt] = []
    for payment in _unmatched_payments(conn, entity_id, by_ref):
        if _already_applied(conn, entity_id, payment.entry_ref):
            continue
        open_calls = load_open_calls(
            conn,
            entity_id,
            investors_path=investors_file,
            calls_path=calls_file,
        )
        proposal = propose_match(payment, open_calls)
        verification = verify_match(
            conn,
            entity_id,
            payment,
            investor_id=proposal.investor_id,
            call_reference=proposal.call_reference,
            investors_path=investors_file,
            calls_path=calls_file,
        )
        attempt = _settle(
            conn,
            entity_id,
            payment,
            open_calls,
            proposal,
            verification,
            sanctions,
        )
        attempts.append(attempt)
    return tuple(attempts)


def _settle(
    conn: sqlite3.Connection,
    entity_id: int,
    payment: UnmatchedPayment,
    open_calls: tuple,
    proposal: MatchProposal,
    verification: Verification,
    sanctions: tuple,
) -> MatchAttempt:
    """Verify, maybe post, supersede the unmatched exception, and record proof."""
    applied = False
    held = False
    late = False
    payment_checks: tuple = ()
    if verification.passed and verification.call is not None and not _already_applied(
        conn, entity_id, payment.entry_ref
    ):
        payment_checks = check_payment(
            conn,
            entity_id=entity_id,
            on_date=payment.value_date,
            direction="incoming",
            payer_name=payment.payer_name,
            payer_country=payment.payer_country,
            bank_name=payment.payer_bank_name,
            bank_country=payment.payer_bank_country,
            payment_method=payment.payment_method,
            investor_name=verification.call.investor_name,
            sanctions=sanctions,
        )
        if any(check.status == "fail" for check in payment_checks):
            held = True
            _raise_failed_checks(conn, entity_id, payment, verification.call.investor_id, payment_checks)
            _supersede(
                conn,
                payment,
                entity_id=entity_id,
                investor_id=verification.call.investor_id,
                status="resolved",
                reason=(
                    "Identified by AI proposal and verified by code as "
                    f"{verification.call.investor_id} {verification.call.call_reference}; "
                    "now held pending review."
                ),
            )
            detail = "held"
        else:
            _post_apply(conn, entity_id, payment, verification.call.investor_id, verification.call.due_date)
            applied = True
            _supersede(
                conn,
                payment,
                entity_id=entity_id,
                investor_id=verification.call.investor_id,
                status="resolved",
                reason=(
                    "Matched by AI proposal and verified by code to "
                    f"{verification.call.investor_id} {verification.call.call_reference}."
                ),
            )
            late = _raise_late(conn, entity_id, payment, verification.call)
            detail = "applied"
    else:
        _supersede(
            conn,
            payment,
            entity_id=entity_id,
            investor_id=None,
            status="open",
            reason=_rejection_reason(verification),
        )
        detail = "no_proposal" if not proposal.proposed else "rejected"
    proof_id = _record_proof(
        conn,
        payment,
        open_calls,
        proposal,
        verification,
        payment_checks,
        detail,
    )
    return MatchAttempt(
        entry_ref=payment.entry_ref,
        investor_id=proposal.investor_id,
        call_reference=proposal.call_reference,
        verified=verification.passed,
        applied=applied,
        held=held,
        late=late,
        model=proposal.model,
        proof_id=proof_id,
        detail=detail,
    )


def _rejection_reason(verification: Verification) -> str:
    failed = [f"{check.name}: {check.detail}" for check in verification.checks if not check.passed]
    if not failed:
        return "AI match was not applied. No proposal was returned."
    return "AI match was not applied. " + " ".join(failed)


def _raise_failed_checks(
    conn: sqlite3.Connection,
    entity_id: int,
    payment: UnmatchedPayment,
    investor_id: str,
    checks: tuple,
) -> None:
    for check in checks:
        if check.status != "fail":
            continue
        if not check.exception_type or not check.owner:
            raise RuntimeError("A failed check must name an exception and an owner.")
        record_exception(
            conn,
            exception_type=check.exception_type,
            entity_id=entity_id,
            investor_id=investor_id,
            payment_ref=payment.entry_ref,
            reason=check.reason,
            owner=check.owner,
            status="open",
        )


def _raise_late(conn: sqlite3.Connection, entity_id: int, payment: UnmatchedPayment, call) -> bool:
    days_late = (date.fromisoformat(payment.value_date) - date.fromisoformat(call.due_date)).days
    if days_late <= 0:
        return False
    follow_up = "Chase the investor." if days_late >= 30 else "Marked late."
    record_exception(
        conn,
        exception_type="late",
        entity_id=entity_id,
        investor_id=call.investor_id,
        payment_ref=payment.entry_ref,
        reason=(
            f"Value date {payment.value_date} is {days_late} days after the due date "
            f"{call.due_date}. {follow_up}"
        ),
        owner=OPERATIONS,
        status="open",
    )
    return True


def _supersede(
    conn: sqlite3.Connection,
    payment: UnmatchedPayment,
    *,
    entity_id: int,
    investor_id: str | None,
    status: str,
    reason: str,
) -> int:
    return record_exception(
        conn,
        exception_type="unmatched",
        entity_id=entity_id,
        investor_id=investor_id,
        payment_ref=payment.entry_ref,
        reason=reason,
        owner=OPERATIONS,
        status=status,
        supersedes_id=payment.exception_id,
    )


def _post_apply(
    conn: sqlite3.Connection,
    entity_id: int,
    payment: UnmatchedPayment,
    investor_id: str,
    due_date: str,
) -> int:
    suspense = _account(conn, entity_id, SUSPENSE_ACCOUNT, payment.currency)
    receivable = _account(conn, entity_id, f"{investor_id}{_RECEIVABLE}", payment.currency)
    return post_entry(
        conn,
        entity_id=entity_id,
        entry_date=payment.value_date,
        description=f"Apply {payment.entry_ref} to {investor_id} capital call due {due_date}",
        made_by="ai-matcher",
        lines=[
            JournalLine(account_id=suspense, debit=payment.amount_cents, credit=0),
            JournalLine(account_id=receivable, debit=0, credit=payment.amount_cents),
        ],
    )


def _record_proof(
    conn: sqlite3.Connection,
    payment: UnmatchedPayment,
    open_calls: tuple,
    proposal: MatchProposal,
    verification: Verification,
    payment_checks: tuple,
    result: str,
) -> int:
    checks: list[dict[str, object]] = [
        {"name": check.name, "passed": check.passed, "detail": check.detail}
        for check in verification.checks
    ]
    for check in payment_checks:
        checks.append(
            {
                "name": check.name,
                "passed": check.status != "fail",
                "detail": check.reason,
            }
        )
    return record_proof(
        conn,
        task_id=f"ai-match-{payment.entry_ref}",
        agent_name="match-proposer",
        task_type="ai_match",
        inputs={
            "prompt": build_prompt(payment, open_calls),
            "payment": {
                "entry_ref": payment.entry_ref,
                "amount": _money(payment.amount_cents),
                "currency": payment.currency,
                "value_date": payment.value_date,
                "payer_name": payment.payer_name,
                "payer_country": payment.payer_country,
                "payer_bank": payment.payer_bank_name,
                "reference": payment.reference,
            },
            "open_calls": [asdict(call) for call in open_calls],
            "proposal": {
                "investor_id": proposal.investor_id,
                "call_reference": proposal.call_reference,
                "reason": proposal.reason,
            },
        },
        checks_run=checks,
        result=result,
        ai_model=proposal.model,
        approver=None,
    )


def _unmatched_payments(
    conn: sqlite3.Connection,
    entity_id: int,
    by_ref: dict[str, StatementPayment],
) -> tuple[UnmatchedPayment, ...]:
    exceptions = _open_unmatched(conn, entity_id)
    payments: list[UnmatchedPayment] = []
    for entry_ref, receipt in _receipts(conn, entity_id).items():
        row = exceptions.get(entry_ref)
        if row is None or receipt.net_cents != receipt.amount_cents or receipt.amount_cents <= 0:
            continue
        statement = by_ref.get(entry_ref)
        payer_name = receipt.payer_name if statement is None else statement.payer_name
        payments.append(
            UnmatchedPayment(
                entry_ref=entry_ref,
                amount_cents=receipt.amount_cents,
                currency=receipt.currency,
                value_date=receipt.value_date,
                payer_name=payer_name,
                payer_country="" if statement is None else statement.payer_country,
                payer_bank_name="" if statement is None else statement.payer_bank_name,
                payer_bank_country="" if statement is None else statement.payer_bank_country,
                payment_method="" if statement is None else statement.payment_method,
                reference="" if statement is None else statement.reference,
                exception_id=int(row["id"]),
            )
        )
    payments.sort(key=lambda payment: (payment.value_date, payment.entry_ref))
    return tuple(payments)


@dataclass
class _Receipt:
    amount_cents: int
    net_cents: int
    currency: str
    value_date: str
    payer_name: str


def _receipts(conn: sqlite3.Connection, entity_id: int) -> dict[str, _Receipt]:
    rows = conn.execute(
        """
        SELECT journal_entries.description AS description,
               journal_entries.entry_date AS entry_date,
               accounts.currency AS currency,
               journal_lines.debit AS debit,
               journal_lines.credit AS credit
        FROM journal_lines
        JOIN journal_entries ON journal_entries.id = journal_lines.journal_entry_id
        JOIN accounts ON accounts.id = journal_lines.account_id
        WHERE journal_entries.entity_id = ?
          AND accounts.name = ?
        ORDER BY journal_entries.id, journal_lines.id
        """,
        (entity_id, SUSPENSE_ACCOUNT),
    ).fetchall()
    found: dict[str, _Receipt] = {}
    for row in rows:
        description = str(row["description"])
        match = _RECEIPT.match(description)
        if match is None or int(row["credit"]) <= 0:
            continue
        entry_ref = match.group(1)
        found[entry_ref] = _Receipt(
            amount_cents=int(row["credit"]),
            net_cents=0,
            currency=str(row["currency"]),
            value_date=str(row["entry_date"]),
            payer_name=match.group(2),
        )
    nets: dict[str, int] = {}
    for row in rows:
        ref = _payment_ref(str(row["description"]))
        if ref is None:
            continue
        nets[ref] = nets.get(ref, 0) + int(row["credit"]) - int(row["debit"])
    for entry_ref, receipt in found.items():
        receipt.net_cents = nets.get(entry_ref, 0)
    return found


def _payment_ref(description: str) -> str | None:
    receipt = _RECEIPT.match(description)
    if receipt is not None:
        return receipt.group(1)
    if description.startswith("Apply "):
        parts = description.split(" ", 2)
        if len(parts) >= 2:
            return parts[1]
    return None


def _open_unmatched(conn: sqlite3.Connection, entity_id: int) -> dict[str, sqlite3.Row]:
    found: dict[str, sqlite3.Row] = {}
    for row in open_exceptions(conn, entity_id=entity_id):
        if row["status"] != "open" or row["exception_type"] != "unmatched":
            continue
        if row["payment_ref"] is None:
            continue
        found[str(row["payment_ref"])] = row
    return found


def _statement_payments(paths: Sequence[Path]) -> dict[str, StatementPayment]:
    found: dict[str, StatementPayment] = {}
    for path in paths:
        if not path.exists():
            continue
        for payment in read_statement(path).payments:
            found[payment.entry_ref] = payment
    return found


def _already_applied(conn: sqlite3.Connection, entity_id: int, entry_ref: str) -> bool:
    prefix = f"Apply {entry_ref} to "
    row = conn.execute(
        """
        SELECT id FROM journal_entries
        WHERE entity_id = ? AND substr(description, 1, ?) = ?
        LIMIT 1
        """,
        (entity_id, len(prefix), prefix),
    ).fetchone()
    return row is not None


def _require_fund(conn: sqlite3.Connection, entity_id: int) -> None:
    row = conn.execute(
        "SELECT id, type FROM entities WHERE id = ?",
        (entity_id,),
    ).fetchone()
    if row is None or row["type"] != "fund":
        raise RuntimeError(f"Entity {entity_id} is not a fund on the ledger.")


def _money(cents: int) -> str:
    return f"{cents // 100}.{cents % 100:02d}"


def _reject_answer_key(path: Path) -> None:
    if path.name == "answer_key.csv":
        raise RuntimeError("The match agents must not read the answer key.")
