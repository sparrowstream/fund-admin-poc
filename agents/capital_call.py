"""Run one capital call from proposal through to the ledger.

The maker proposes. The checker recomputes the call on its own. A named
GP approver then has to approve. The ledger is posted only when the checker
agrees and that approval is present. A call number that is already on the
fund's books is refused: an exception is recorded and nothing is posted.
Each investor gets one balanced entry in the fund's books: debit capital
call receivable, credit called capital.

Every step writes a proof-of-work row. The model used is none.
This file does not read data/test/answer_key.csv.
"""

from __future__ import annotations

import uuid
from pathlib import Path

import sqlite3

from agents import call_checker, call_maker
from agents.call_types import CallProposal, CapitalCallResult, CheckReport
from ledger.db import require_text
from ledger.exceptions import OPERATIONS, record_exception
from ledger.journal import JournalLine, create_account, post_entry
from ledger.proof import record_proof


def run_capital_call(
    conn: sqlite3.Connection,
    *,
    fund_name: str,
    call_number: int,
    call_percent: int,
    purpose: str,
    due_date: str,
    notice_date: str,
    gp_approver: str | None,
    investors_path: Path | None = None,
    task_id: str | None = None,
) -> CapitalCallResult:
    """Propose, check, and post a call when the GP has approved it.

    call_number identifies the call inside the fund. The same number cannot
    be posted twice.
    """
    number = _call_number(call_number)
    call_task = task_id or f"capital-call-{uuid.uuid4().hex}"
    proposal = call_maker.propose(
        conn,
        fund_name=fund_name,
        call_percent=call_percent,
        purpose=purpose,
        due_date=due_date,
        notice_date=notice_date,
        investors_path=investors_path,
    )
    proof_ids = [
        _proof(
            conn,
            task_id=call_task,
            agent_name="call-maker",
            task_type="capital_call_maker",
            inputs=_proposal_inputs(proposal),
            checks_run=["fund settings", "pro rata amounts"],
            result="proposed" if proposal.accepted else "refused",
            approver=None,
        )
    ]
    if not proposal.accepted:
        reason = "; ".join(proposal.reasons)
        proof_ids.append(
            _exception(conn, call_task, proposal, None, reason or "The maker refused the call.")
        )
        return CapitalCallResult(
            status="refused",
            task_id=call_task,
            proposal=proposal,
            check=None,
            entry_ids=(),
            proof_ids=tuple(proof_ids),
            detail=reason,
        )

    report = call_checker.check(conn, proposal)
    proof_ids.append(
        _proof(
            conn,
            task_id=call_task,
            agent_name="call-checker",
            task_type="capital_call_checker",
            inputs=_proposal_inputs(proposal),
            checks_run=list(report.reasons) or ["amounts recomputed", "fund settings rechecked"],
            result="agree" if report.agrees else "disagree",
            approver=None,
        )
    )
    if not report.agrees:
        reason = "; ".join(report.reasons) or "The checker disagreed."
        proof_ids.append(_exception(conn, call_task, proposal, report, reason))
        return CapitalCallResult(
            status="exception",
            task_id=call_task,
            proposal=proposal,
            check=report,
            entry_ids=(),
            proof_ids=tuple(proof_ids),
            detail=reason,
        )

    approver = _approver_name(gp_approver)
    if approver is None:
        reason = "GP approval is missing."
        proof_ids.append(_exception(conn, call_task, proposal, report, reason))
        return CapitalCallResult(
            status="exception",
            task_id=call_task,
            proposal=proposal,
            check=report,
            entry_ids=(),
            proof_ids=tuple(proof_ids),
            detail=reason,
        )

    if proposal.entity_id is None:
        raise RuntimeError("Cannot post a call without a fund.")
    if _call_number_posted(conn, proposal.entity_id, number):
        reason = (
            f"Call {number} is already posted for {proposal.fund_name}. "
            "The second attempt was not posted."
        )
        record_exception(
            conn,
            exception_type="duplicate_call",
            entity_id=proposal.entity_id,
            investor_id=None,
            payment_ref=None,
            reason=reason,
            owner=OPERATIONS,
            status="open",
        )
        proof_ids.append(_exception(conn, call_task, proposal, report, reason))
        return CapitalCallResult(
            status="exception",
            task_id=call_task,
            proposal=proposal,
            check=report,
            entry_ids=(),
            proof_ids=tuple(proof_ids),
            detail=reason,
        )

    proof_ids.append(
        _proof(
            conn,
            task_id=call_task,
            agent_name="gp-approver",
            task_type="capital_call_approval",
            inputs={"fund_name": proposal.fund_name, "purpose": proposal.purpose},
            checks_run=["checker agreed"],
            result="approved",
            approver=approver,
        )
    )
    entry_ids = _post(conn, proposal, number)
    proof_ids.append(
        _proof(
            conn,
            task_id=call_task,
            agent_name="capital-call-workflow",
            task_type="capital_call_posting",
            inputs={
                "entry_ids": entry_ids,
                "call_total_cents": proposal.call_total_cents,
            },
            checks_run=["checker agreed", "GP approved"],
            result="posted",
            approver=approver,
        )
    )
    return CapitalCallResult(
        status="posted",
        task_id=call_task,
        proposal=proposal,
        check=report,
        entry_ids=tuple(entry_ids),
        proof_ids=tuple(proof_ids),
        detail="posted",
    )


def _post(conn: sqlite3.Connection, proposal: CallProposal, call_number: int) -> list[int]:
    if proposal.entity_id is None:
        raise RuntimeError("Cannot post a call without a fund.")
    entry_ids: list[int] = []
    for line in proposal.lines:
        if line.amount_cents <= 0:
            continue
        receivable = _account(
            conn,
            proposal.entity_id,
            f"{line.investor_id} capital call receivable",
            proposal.currency,
        )
        called = _account(
            conn,
            proposal.entity_id,
            f"{line.investor_id} called capital",
            proposal.currency,
        )
        entry_ids.append(
            post_entry(
                conn,
                entity_id=proposal.entity_id,
                entry_date=proposal.notice_date,
                description=(
                    f"Capital call {proposal.purpose} for {line.investor_name} "
                    f"({line.investor_id}), due {proposal.due_date}, call {call_number}"
                ),
                made_by="capital-call-workflow",
                lines=[
                    JournalLine(account_id=receivable, debit=line.amount_cents, credit=0),
                    JournalLine(account_id=called, debit=0, credit=line.amount_cents),
                ],
            )
        )
    return entry_ids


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


def _exception(
    conn: sqlite3.Connection,
    task_id: str,
    proposal: CallProposal,
    report: CheckReport | None,
    reason: str,
) -> int:
    return _proof(
        conn,
        task_id=task_id,
        agent_name="capital-call-workflow",
        task_type="capital_call_exception",
        inputs={"fund_name": proposal.fund_name, "purpose": proposal.purpose},
        checks_run=[reason],
        result="exception",
        approver=None,
    )


def _proof(
    conn: sqlite3.Connection,
    *,
    task_id: str,
    agent_name: str,
    task_type: str,
    inputs: dict[str, object],
    checks_run: list[str],
    result: str,
    approver: str | None,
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
        approver=approver,
    )


def _proposal_inputs(proposal: CallProposal) -> dict[str, object]:
    return {
        "fund_name": proposal.fund_name,
        "call_percent": proposal.call_percent,
        "purpose": proposal.purpose,
        "notice_date": proposal.notice_date,
        "due_date": proposal.due_date,
        "call_total_cents": proposal.call_total_cents,
        "lines": [
            {"investor_id": line.investor_id, "amount_cents": line.amount_cents}
            for line in proposal.lines
        ],
    }


def _call_number(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("call_number must be a whole number.")
    if value <= 0:
        raise ValueError("call_number must be a positive whole number.")
    return value


def _call_number_posted(conn: sqlite3.Connection, entity_id: int, call_number: int) -> bool:
    """True when this fund already has a journal entry for that call number."""
    row = conn.execute(
        """
        SELECT id
        FROM journal_entries
        WHERE entity_id = ?
          AND description LIKE ('Capital call %, call ' || ?)
        LIMIT 1
        """,
        (entity_id, str(call_number)),
    ).fetchone()
    return row is not None


def _approver_name(value: str | None) -> str | None:
    if value is None:
        return None
    try:
        name = require_text(value, "gp_approver")
    except (TypeError, ValueError):
        return None
    if name.lower() == "none":
        return None
    return name
