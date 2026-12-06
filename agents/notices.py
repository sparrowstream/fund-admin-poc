"""Fill and release investor notices for one posted capital call.

The writer supplies the wording. This module fills the placeholders from
the posted ledger entries and the test data, using the payment reference
the call file already uses for that investor and call. The checker then
reviews every notice on its own. Files are written only when the checker
agrees. A failure releases nothing and records an exception.

Every step writes a proof-of-work row. The model is the one that wrote the
wording, or none when the fixed template was used.

This file does not read data/test/answer_key.csv.
"""

from __future__ import annotations

import csv
import re
import sqlite3
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from agents.call_types import CapitalCallResult
from agents.notice_checker import check_notices
from agents.notice_types import NoticeResult, NoticeWording
from agents.notice_writer import write_wording
from ledger.proof import record_proof
from ledger.settings import (
    RECEIVING_ACCOUNT_NUMBER,
    RECEIVING_BANK_BIC,
    RECEIVING_BANK_CURRENCY,
    RECEIVING_BANK_NAME,
    setting_value,
)

WordingWriter = Callable[[str, str], NoticeWording]

_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_NOTICE_DIR = _ROOT / "data" / "output" / "notices"
DEFAULT_INVESTORS_PATH = _ROOT / "data" / "test" / "investors.csv"
DEFAULT_CALLS_PATH = _ROOT / "data" / "test" / "calls.csv"

_TOKENS = (
    "investor_name",
    "amount",
    "currency",
    "due_date",
    "notice_date",
    "payment_reference",
    "bank_details",
)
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


def issue_notices(
    conn: sqlite3.Connection,
    call: CapitalCallResult,
    *,
    writer: WordingWriter | None = None,
    output_dir: Path | None = None,
    investors_path: Path | None = None,
    calls_path: Path | None = None,
) -> NoticeResult:
    """Write one notice per investor when the checker agrees."""
    investors = DEFAULT_INVESTORS_PATH if investors_path is None else Path(investors_path)
    calls = DEFAULT_CALLS_PATH if calls_path is None else Path(calls_path)
    _reject_answer_key(investors)
    _reject_answer_key(calls)
    folder = DEFAULT_NOTICE_DIR if output_dir is None else Path(output_dir)
    task_id = call.task_id or f"notices-{uuid.uuid4().hex}"
    proof_ids: list[int] = []

    if call.status != "posted" or not call.entry_ids or call.proposal.entity_id is None:
        reason = "Notices are issued only for a posted capital call."
        proof_ids.append(
            _proof(
                conn,
                task_id=task_id,
                agent_name="notice-workflow",
                task_type="notice_exception",
                inputs={"fund_name": call.proposal.fund_name, "purpose": call.proposal.purpose},
                checks_run=[reason],
                result="exception",
                model="none",
            )
        )
        return NoticeResult(
            status="exception",
            task_id=task_id,
            model="none",
            notice_paths=(),
            proof_ids=tuple(proof_ids),
            detail=reason,
            check=None,
        )

    write = write_wording if writer is None else writer
    wording = write(call.proposal.fund_name, call.proposal.purpose)
    model = wording.model or "none"
    proof_ids.append(
        _proof(
            conn,
            task_id=task_id,
            agent_name="notice-writer",
            task_type="notice_writer",
            inputs={
                "fund_name": call.proposal.fund_name,
                "purpose": call.proposal.purpose,
            },
            checks_run=[wording.note],
            result="drafted",
            model=model,
        )
    )

    prepared, prepare_reason = _prepare(conn, call, wording.template, investors, calls)
    if prepared is None:
        proof_ids.append(
            _exception(conn, task_id, call, model, prepare_reason or "The notices could not be filled.")
        )
        return NoticeResult(
            status="exception",
            task_id=task_id,
            model=model,
            notice_paths=(),
            proof_ids=tuple(proof_ids),
            detail=prepare_reason or "The notices could not be filled.",
            check=None,
        )

    proof_ids.append(
        _proof(
            conn,
            task_id=task_id,
            agent_name="notice-workflow",
            task_type="notice_fill",
            inputs={
                "fund_name": call.proposal.fund_name,
                "call_id": prepared["call_id"],
                "investors": prepared["filled_for"],
            },
            checks_run=["placeholders filled from the ledger and the call file"],
            result="filled",
            model=model,
        )
    )

    report = check_notices(
        conn,
        entity_id=int(call.proposal.entity_id),
        entry_ids=call.entry_ids,
        template=wording.template,
        bodies=prepared["bodies"],
        investors_path=investors,
        calls_path=calls,
    )
    proof_ids.append(
        _proof(
            conn,
            task_id=task_id,
            agent_name="notice-checker",
            task_type="notice_checker",
            inputs={"fund_name": call.proposal.fund_name, "call_id": prepared["call_id"]},
            checks_run=list(report.reasons)
            or [
                "amount",
                "currency",
                "due date",
                "payment reference",
                "wording has no other numbers",
                "notice period",
            ],
            result="agree" if report.agrees else "disagree",
            model=model,
        )
    )
    if not report.agrees:
        reason = "; ".join(report.reasons) or "The notice checker disagreed."
        proof_ids.append(_exception(conn, task_id, call, model, reason))
        return NoticeResult(
            status="exception",
            task_id=task_id,
            model=model,
            notice_paths=(),
            proof_ids=tuple(proof_ids),
            detail=reason,
            check=report,
        )

    paths = _write_notices(folder, prepared["call_id"], prepared["bodies"])
    proof_ids.append(
        _proof(
            conn,
            task_id=task_id,
            agent_name="notice-workflow",
            task_type="notice_release",
            inputs={"call_id": prepared["call_id"], "paths": paths},
            checks_run=["checker agreed"],
            result="released",
            model=model,
        )
    )
    return NoticeResult(
        status="released",
        task_id=task_id,
        model=model,
        notice_paths=tuple(paths),
        proof_ids=tuple(proof_ids),
        detail="released",
        check=report,
    )


def _prepare(
    conn: sqlite3.Connection,
    call: CapitalCallResult,
    template: str,
    investors_path: Path,
    calls_path: Path,
) -> tuple[dict[str, object], str] | tuple[None, str]:
    """Fill one letter per posted investor. Nothing is written here."""
    entity_id = call.proposal.entity_id
    if entity_id is None:
        return None, "The posted call does not name a fund."
    posted, problems = _posted_lines(conn, entity_id, call.entry_ids)
    if problems:
        return None, "; ".join(problems)
    if not posted:
        return None, "The call has no posted investor amounts."
    due_dates = {line["due_date"] for line in posted}
    currencies = {line["currency"] for line in posted}
    if len(due_dates) != 1 or len(currencies) != 1:
        return None, "The posted entries do not share one due date and currency."
    due_date = due_dates.pop()
    currency = currencies.pop()
    if currency != call.proposal.currency:
        return None, "The posted currency does not match the fund."
    holders = _investor_ids(investors_path, call.proposal.fund_name)
    call_rows = _call_rows(calls_path, call.proposal.fund_name, currency, due_date)
    notice_date = posted[0]["notice_date"]
    receiving = _receiving_account(conn, entity_id, notice_date)
    if receiving is None:
        return None, "The fund has no receiving bank account setting."
    if receiving["currency"] != currency:
        return None, "The receiving account currency does not match the fund."
    bodies: dict[str, str] = {}
    filled_for: list[dict[str, str]] = []
    call_ids: set[str] = set()
    call_numbers: set[str] = set()
    gaps: list[str] = []
    bank_details = _fund_bank_details(receiving)
    for line in posted:
        investor_id = line["investor_id"]
        call_row = call_rows.get(investor_id)
        if investor_id not in holders:
            gaps.append(f"{investor_id} is not in the investor file.")
            continue
        if call_row is None:
            gaps.append(f"{investor_id} has no payment reference in the call file.")
            continue
        if not call_row["call_number"]:
            gaps.append(f"{investor_id} has no call number in the call file.")
            continue
        call_ids.add(call_row["call_id"])
        call_numbers.add(call_row["call_number"])
        amount = _money_from_cents(int(line["amount_cents"]))
        reference = call_row["payment_reference"]
        bodies[investor_id] = _letter(
            template,
            {
                "investor_name": line["investor_name"],
                "amount": amount,
                "currency": currency,
                "due_date": line["due_date"],
                "notice_date": line["notice_date"],
                "payment_reference": reference,
                "bank_details": bank_details,
            },
            line["notice_date"],
            call_row["call_number"],
        )
        filled_for.append(
            {
                "investor_id": investor_id,
                "amount": amount,
                "payment_reference": reference,
            }
        )
    if gaps:
        return None, "; ".join(gaps)
    if len(call_ids) != 1 or len(call_numbers) != 1:
        return None, "The call file does not name one call for these notices."
    return {
        "call_id": call_ids.pop(),
        "bodies": bodies,
        "filled_for": filled_for,
    }, ""


def _posted_lines(
    conn: sqlite3.Connection,
    entity_id: int,
    entry_ids: Sequence[int],
) -> tuple[list[dict[str, str]], list[str]]:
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
        if row is None or int(row["entity_id"]) != entity_id:
            problems.append(f"Journal entry {entry_id} is not a posting of this fund.")
            continue
        match = _DESCRIPTION.fullmatch(str(row["description"]))
        if match is None:
            problems.append(f"Journal entry {entry_id} is not a capital call posting.")
            continue
        debits = conn.execute(
            """
            SELECT accounts.name AS account_name, accounts.currency AS currency,
                   journal_lines.debit AS debit
            FROM journal_lines
            JOIN accounts ON accounts.id = journal_lines.account_id
            WHERE journal_lines.journal_entry_id = ? AND journal_lines.debit > 0
            """,
            (entry_id,),
        ).fetchall()
        receivable = [
            item for item in debits if str(item["account_name"]).endswith(_RECEIVABLE)
        ]
        if len(receivable) != 1:
            problems.append(f"Journal entry {entry_id} has no single call receivable.")
            continue
        investor_id = match.group(3)
        account_name = str(receivable[0]["account_name"])
        if account_name[: -len(_RECEIVABLE)] != investor_id:
            problems.append(f"Journal entry {entry_id} does not match {investor_id}.")
            continue
        lines.append(
            {
                "investor_id": investor_id,
                "investor_name": match.group(2).strip(),
                "amount_cents": str(int(receivable[0]["debit"])),
                "currency": str(receivable[0]["currency"]),
                "notice_date": str(row["entry_date"]),
                "due_date": match.group(4),
            }
        )
    lines.sort(key=lambda line: line["investor_id"])
    return lines, problems


def _investor_ids(path: Path, fund_name: str) -> set[str]:
    found: set[str] = set()
    with path.open(encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            if raw.get("fund_name") != fund_name:
                continue
            found.add(str(raw["investor_id"]).strip())
    return found


def _receiving_account(
    conn: sqlite3.Connection, entity_id: int, on_date: str
) -> dict[str, str] | None:
    """The fund's own receiving bank, from the settings in force on on_date."""
    stored = {
        "bank_name": setting_value(conn, entity_id, RECEIVING_BANK_NAME, on_date),
        "account_number": setting_value(conn, entity_id, RECEIVING_ACCOUNT_NUMBER, on_date),
        "bic": setting_value(conn, entity_id, RECEIVING_BANK_BIC, on_date),
        "currency": setting_value(conn, entity_id, RECEIVING_BANK_CURRENCY, on_date),
    }
    if any(value is None or not str(value).strip() for value in stored.values()):
        return None
    return {key: str(value).strip() for key, value in stored.items()}


def _call_rows(
    path: Path,
    fund_name: str,
    currency: str,
    due_date: str,
) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            if raw.get("fund_name") != fund_name:
                continue
            if raw.get("currency") != currency or raw.get("due_date") != due_date:
                continue
            investor_id = str(raw["investor_id"]).strip()
            rows[investor_id] = {
                "call_id": str(raw["call_id"]).strip(),
                "call_number": str(raw.get("call_number") or "").strip(),
                "currency": str(raw["currency"]).strip(),
                "amount_due": str(raw["amount_due"]).strip(),
                "payment_reference": str(raw["payment_reference"]).strip(),
            }
    return rows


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
    """Plain-text letter with the notice date and call number at the top."""
    body = _plain(_fill(_plain(template), values))
    return f"Notice date: {notice_date}\nCall number: {call_number}\n\n{body}"


def _plain(text: str) -> str:
    """UTF-8 text that uses a normal hyphen instead of a long dash."""
    return text.translate(_PLAIN)


def _money_from_cents(cents: int) -> str:
    """Units and cents with thousands separators, such as 600,000.00."""
    return f"{cents // 100:,}.{cents % 100:02d}"


def _write_notices(folder: Path, call_id: str, bodies: Mapping[str, str]) -> list[str]:
    """Write the letters only after the checker has agreed."""
    call_dir = folder / call_id
    call_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    for investor_id in sorted(bodies):
        path = call_dir / f"{investor_id}.txt"
        path.write_text(bodies[investor_id], encoding="utf-8", newline="\n")
        paths.append(str(path))
    return paths


def _exception(
    conn: sqlite3.Connection,
    task_id: str,
    call: CapitalCallResult,
    model: str,
    reason: str,
) -> int:
    return _proof(
        conn,
        task_id=task_id,
        agent_name="notice-workflow",
        task_type="notice_exception",
        inputs={"fund_name": call.proposal.fund_name, "purpose": call.proposal.purpose},
        checks_run=[reason],
        result="exception",
        model=model,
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
    model: str,
) -> int:
    return record_proof(
        conn,
        task_id=task_id,
        agent_name=agent_name,
        task_type=task_type,
        inputs=inputs,
        checks_run=checks_run,
        result=result,
        ai_model=model,
        approver=None,
    )


def _reject_answer_key(path: Path) -> None:
    if path.name == "answer_key.csv":
        raise RuntimeError("The notice agents must not read the answer key.")
