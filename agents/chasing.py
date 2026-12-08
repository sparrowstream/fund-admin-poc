"""Chase unpaid capital calls and escalate a potential default to the GP.

Reminder stages are written, checked, and stored once for each investor
and call. The GP escalation stage records an exception and does not write
a letter. A GP decision supersedes that exception and posts nothing to
the ledger.

Every action writes one proof-of-work row. The model is the one that
wrote the wording, or none when no model was used.

This file does not read data/test/answer_key.csv. Chasing must not read
the answer key.
"""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from agents.arrears import ArrearsItem, arrears
from agents.chaser_checker import (
    check_letter,
    fill_letter,
    letter_values,
    money_from_cents,
    receiving_account,
)
from agents.chaser_writer import ChaserWording, write_chaser_wording
from ledger.db import require_id, require_text, utc_now
from ledger.exceptions import OPERATIONS, open_exceptions, record_exception
from ledger.proof import record_proof
from ledger.settings import DEFAULT_INTEREST_RATE, setting_value

WordingWriter = Callable[[str, str], ChaserWording]
_LETTER_STAGES = ("first_reminder", "second_reminder")
_DECISIONS = ("extend", "declare_default")
_AGENT = "chaser"


@dataclass(frozen=True)
class ChaseAction:
    """What chasing did with one arrears line on this date."""

    investor_id: str
    investor_name: str
    call_reference: str
    due_date: str
    outstanding_cents: int
    currency: str
    weekdays_overdue: int
    stage: str
    letter_stored: bool
    model: str
    possible_unidentified_payment: bool
    proof_id: int


@dataclass(frozen=True)
class ChaseResult:
    """The actions taken for one fund on one date."""

    entity_id: int
    as_of_date: str
    actions: tuple[ChaseAction, ...]


def run_chasing(
    conn: sqlite3.Connection,
    entity_id: int,
    as_of_date: str,
    *,
    writer: WordingWriter | None = None,
    calls_path: Path | None = None,
) -> ChaseResult:
    """Chase every arrears line for this fund as of this date."""
    owner_id = require_id(entity_id, "entity_id")
    as_of = require_text(as_of_date, "as_of_date")
    if calls_path is not None and Path(calls_path).name == "answer_key.csv":
        raise RuntimeError("Chasing must not read the answer key.")
    lines = arrears(conn, owner_id, as_of, calls_path=calls_path)
    fund_name = _fund_name(conn, owner_id)
    write = write_chaser_wording if writer is None else writer
    wording: dict[str, ChaserWording] = {}
    for stage in _LETTER_STAGES:
        if any(_needs_letter(conn, owner_id, line, stage) for line in lines):
            wording[stage] = write(fund_name, stage)
    actions = tuple(
        _act(
            conn,
            owner_id,
            fund_name,
            as_of,
            line,
            wording.get(line.stage),
            calls_path,
        )
        for line in lines
    )
    return ChaseResult(entity_id=owner_id, as_of_date=as_of, actions=actions)


def record_gp_default_decision(
    conn: sqlite3.Connection,
    entity_id: int,
    investor_id: str,
    call_reference: str,
    decision: str,
    gp_approver: str,
) -> int:
    """Record a named GP's decision and resolve the potential-default exception.

    The decision is extend or declare_default. Nothing is posted to the journal.
    """
    owner_id = require_id(entity_id, "entity_id")
    investor = require_text(investor_id, "investor_id")
    reference = require_text(call_reference, "call_reference")
    if decision not in _DECISIONS:
        raise ValueError("decision must be extend or declare_default.")
    approver = require_text(gp_approver, "gp_approver")
    open_row = _potential_default(conn, owner_id, investor, reference)
    if open_row is None or open_row["status"] != "open":
        raise ValueError("There is no open potential default for this investor and call.")
    reason = f"GP {approver} decided to {decision} on {reference}."
    record_exception(
        conn,
        exception_type="potential_default",
        entity_id=owner_id,
        investor_id=investor,
        payment_ref=reference,
        reason=reason,
        owner=OPERATIONS,
        status="resolved",
        supersedes_id=int(open_row["id"]),
    )
    return record_proof(
        conn,
        task_id=f"gp-decision-{owner_id}-{investor}-{reference}-{uuid.uuid4().hex}",
        agent_name=_AGENT,
        task_type="gp_default_decision",
        inputs={
            "entity_id": owner_id,
            "investor_id": investor,
            "call_reference": reference,
            "decision": decision,
            "gp_approver": approver,
        },
        checks_run=[
            "A GP name was given.",
            "The decision is extend or declare_default.",
            "An open potential default was found.",
            "No journal entry was posted.",
        ],
        result=decision,
        ai_model="none",
        approver=approver,
    )


def _act(
    conn: sqlite3.Connection,
    entity_id: int,
    fund_name: str,
    as_of_date: str,
    line: ArrearsItem,
    wording: ChaserWording | None,
    calls_path: Path | None,
) -> ChaseAction:
    if line.stage in _LETTER_STAGES:
        stored, model, proof_id = _letter(
            conn, entity_id, fund_name, as_of_date, line, wording, calls_path
        )
    elif line.stage == "gp_escalation":
        stored, model, proof_id = False, "none", _escalate(conn, entity_id, as_of_date, line)
    else:
        stored, model = False, "none"
        proof_id = _proof(
            conn,
            entity_id,
            as_of_date,
            line,
            checks=[f"Stage {line.stage} does not send a letter."],
            result=line.stage,
            model="none",
        )
    return ChaseAction(
        investor_id=line.investor_id,
        investor_name=line.investor_name,
        call_reference=line.call_reference,
        due_date=line.due_date,
        outstanding_cents=line.outstanding_cents,
        currency=line.currency,
        weekdays_overdue=line.weekdays_overdue,
        stage=line.stage,
        letter_stored=stored,
        model=model,
        possible_unidentified_payment=line.possible_unidentified_payment,
        proof_id=proof_id,
    )


def _letter(
    conn: sqlite3.Connection,
    entity_id: int,
    fund_name: str,
    as_of_date: str,
    line: ArrearsItem,
    wording: ChaserWording | None,
    calls_path: Path | None,
) -> tuple[bool, str, int]:
    if _letter_exists(conn, entity_id, line):
        proof_id = _proof(
            conn,
            entity_id,
            as_of_date,
            line,
            checks=["This stage was already stored for this investor and call."],
            result="already_stored",
            model="none",
        )
        return False, "none", proof_id
    if wording is None:
        raise RuntimeError(f"No wording was prepared for {line.stage}.")
    account = receiving_account(conn, entity_id, as_of_date) or ""
    body = fill_letter(wording.template, letter_values(line, fund_name, account))
    check = check_letter(
        conn,
        entity_id,
        investor_id=line.investor_id,
        call_reference=line.call_reference,
        due_date=line.due_date,
        as_of_date=as_of_date,
        template=wording.template,
        letter_text=body,
        calls_path=calls_path,
    )
    if not check.agrees:
        proof_id = _proof(
            conn,
            entity_id,
            as_of_date,
            line,
            checks=list(check.reasons) or ["The letter was rejected."],
            result="rejected",
            model=wording.model or "none",
        )
        return False, wording.model or "none", proof_id
    stored = _insert_letter(conn, entity_id, as_of_date, line, body, wording.model or "none")
    if not stored:
        proof_id = _proof(
            conn,
            entity_id,
            as_of_date,
            line,
            checks=["This stage was already stored for this investor and call."],
            result="already_stored",
            model="none",
        )
        return False, "none", proof_id
    proof_id = _proof(
        conn,
        entity_id,
        as_of_date,
        line,
        checks=["The letter matches the ledger and contains no other number or banned word."],
        result="stored",
        model=wording.model or "none",
    )
    return True, wording.model or "none", proof_id


def _escalate(
    conn: sqlite3.Connection,
    entity_id: int,
    as_of_date: str,
    line: ArrearsItem,
) -> int:
    existing = _potential_default(conn, entity_id, line.investor_id, line.call_reference)
    if existing is not None:
        return _proof(
            conn,
            entity_id,
            as_of_date,
            line,
            checks=["A potential default is already recorded for this investor and call."],
            result="already_escalated",
            model="none",
        )
    rate = setting_value(conn, entity_id, DEFAULT_INTEREST_RATE, as_of_date)
    if rate is None or not str(rate).strip():
        raise ValueError(f"The fund has no {DEFAULT_INTEREST_RATE} setting on {as_of_date}.")
    reason = (
        f"Outstanding {money_from_cents(line.outstanding_cents)} {line.currency} "
        f"on {line.call_reference}, {line.weekdays_overdue} weekdays overdue. "
        f"Escalated to GP for decision. Default interest: {str(rate).strip()} per fund agreement."
    )
    if line.possible_unidentified_payment:
        reason += " Possible unidentified payment matches the outstanding amount."
    record_exception(
        conn,
        exception_type="potential_default",
        entity_id=entity_id,
        investor_id=line.investor_id,
        payment_ref=line.call_reference,
        reason=reason,
        owner=OPERATIONS,
        status="open",
    )
    return _proof(
        conn,
        entity_id,
        as_of_date,
        line,
        checks=[
            "The call is at GP escalation.",
            "No letter was written.",
            reason,
        ],
        result="potential_default",
        model="none",
    )


def _needs_letter(
    conn: sqlite3.Connection,
    entity_id: int,
    line: ArrearsItem,
    stage: str,
) -> bool:
    return line.stage == stage and not _letter_exists(conn, entity_id, line)


def _letter_exists(conn: sqlite3.Connection, entity_id: int, line: ArrearsItem) -> bool:
    row = conn.execute(
        """
        SELECT id FROM chasers
        WHERE entity_id = ? AND investor_id = ? AND call_reference = ? AND stage = ?
        """,
        (entity_id, line.investor_id, line.call_reference, line.stage),
    ).fetchone()
    return row is not None


def _insert_letter(
    conn: sqlite3.Connection,
    entity_id: int,
    as_of_date: str,
    line: ArrearsItem,
    letter_text: str,
    model: str,
) -> bool:
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO chasers (
                    entity_id, investor_id, call_reference, stage, as_of_date,
                    letter_text, ai_model, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entity_id,
                    line.investor_id,
                    line.call_reference,
                    line.stage,
                    as_of_date,
                    letter_text,
                    model,
                    utc_now(),
                ),
            )
    except sqlite3.IntegrityError:
        return False
    return True


def _potential_default(
    conn: sqlite3.Connection,
    entity_id: int,
    investor_id: str,
    call_reference: str,
) -> sqlite3.Row | None:
    for row in open_exceptions(conn, entity_id=entity_id, payment_ref=call_reference):
        if row["exception_type"] == "potential_default" and row["investor_id"] == investor_id:
            return row
    return None


def _proof(
    conn: sqlite3.Connection,
    entity_id: int,
    as_of_date: str,
    line: ArrearsItem,
    *,
    checks: list[str],
    result: str,
    model: str,
) -> int:
    return record_proof(
        conn,
        task_id=(
            f"chase-{entity_id}-{as_of_date}-{line.investor_id}-"
            f"{line.call_reference}-{line.stage}-{uuid.uuid4().hex}"
        ),
        agent_name=_AGENT,
        task_type="chase",
        inputs={
            "entity_id": entity_id,
            "as_of_date": as_of_date,
            "investor_id": line.investor_id,
            "call_reference": line.call_reference,
            "due_date": line.due_date,
            "stage": line.stage,
            "outstanding_cents": line.outstanding_cents,
            "weekdays_overdue": line.weekdays_overdue,
            "possible_unidentified_payment": line.possible_unidentified_payment,
        },
        checks_run=checks,
        result=result,
        ai_model=model,
    )


def _fund_name(conn: sqlite3.Connection, entity_id: int) -> str:
    row = conn.execute("SELECT name FROM entities WHERE id = ?", (entity_id,)).fetchone()
    if row is None:
        raise RuntimeError(f"No entity with id {entity_id}.")
    return str(row["name"])
