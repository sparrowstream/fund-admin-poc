"""Prove chasing uses the ledger, stores each reminder once, and escalates to the GP.

Gemini is mocked. These tests do not call the network. They do not read
data/test/answer_key.csv. The agents are not given that file.
"""

from __future__ import annotations

import csv
import sqlite3
from datetime import date, timedelta
from pathlib import Path

import pytest

from agents.arrears import arrears
from agents.call_checker import _weekdays_after
from agents.capital_call import run_capital_call
from agents.cash_matcher import process_statement
from agents.chaser_checker import check_letter, fill_letter, letter_values
from agents.chaser_writer import ChaserWording, write_chaser_wording
from agents.chasing import record_gp_default_decision, run_chasing
from ledger import (
    JournalLine,
    connect,
    create_entity,
    post_entry,
    record_cash_settings,
)
from ledger.exceptions import open_exceptions
from ledger.settings import record_call_settings, record_chase_settings, record_receiving_account
from scripts.demo_cash import run as post_cash

ROOT = Path(__file__).resolve().parent.parent
NS = "urn:iso:std:iso:20022:tech:xsd:camt.053.001.02"
FUND = "Fictional Pocket Test Fund"
NOTICE = "2026-03-02"
DUE = "2026-03-16"
FRIDAY_DUE = "2026-03-20"
PURPOSE = "Fictional test investment"
GP = "Greer Testpartner"
INVESTOR = "Avery Quilltest"
LATE_VALUE = "2026-04-01"


@pytest.fixture
def conn(tmp_path: Path):
    connection = connect(tmp_path / "fund.db")
    yield connection
    connection.close()


def test_outstanding_uses_the_receipt_value_date(conn: sqlite3.Connection, tmp_path: Path) -> None:
    entity_id = _entity(conn)
    people = [
        ("FULL-01", "REF-FULL"),
        ("SHORT-01", "REF-SHORT"),
        ("LATE-01", "REF-LATE"),
        ("SLIP-01", "REF-SLIP"),
    ]
    _write_investors(tmp_path / "investors.csv", [investor_id for investor_id, _ref in people])
    _write_calls(tmp_path / "calls.csv", people, DUE)
    _post_call(conn, tmp_path / "investors.csv", DUE)
    _write_camt(
        tmp_path / "camt.xml",
        [
            _payment("NTRY-FULL", "100.00", "REF-FULL", DUE),
            _payment("NTRY-SHORT", "90.00", "REF-SHORT", DUE),
            _payment("NTRY-LATE", "100.00", "REF-LATE", LATE_VALUE),
        ],
    )
    process_statement(conn, tmp_path / "camt.xml", calls_path=tmp_path / "calls.csv")
    _post_slipped_receipt(conn, entity_id)
    early = _weekdays_after(date.fromisoformat(DUE), 1).isoformat()
    early_rows = {
        item.investor_id: item
        for item in arrears(conn, entity_id, early, calls_path=tmp_path / "calls.csv")
    }
    assert "FULL-01" not in early_rows
    short = early_rows["SHORT-01"]
    assert short.amount_called_cents == 10_000
    assert short.amount_paid_cents == 9_000
    assert short.outstanding_cents == 1_000
    late = early_rows["LATE-01"]
    assert late.amount_paid_cents == 0
    assert late.outstanding_cents == 10_000
    slipped = early_rows["SLIP-01"]
    assert slipped.amount_paid_cents == 0
    assert slipped.outstanding_cents == 10_000
    later = {
        item.investor_id: item
        for item in arrears(conn, entity_id, LATE_VALUE, calls_path=tmp_path / "calls.csv")
    }
    assert "FULL-01" not in later
    assert "LATE-01" not in later
    assert "SLIP-01" not in later
    assert later["SHORT-01"].outstanding_cents == 1_000


def test_stages_follow_the_weekday_settings(conn: sqlite3.Connection, tmp_path: Path) -> None:
    due = date.fromisoformat(FRIDAY_DUE)
    assert due.weekday() == 4
    entity_id = _entity(conn)
    _write_investors(tmp_path / "investors.csv", ["INV-01"])
    _write_calls(tmp_path / "calls.csv", [("INV-01", "REF-01")], FRIDAY_DUE)
    _post_call(conn, tmp_path / "investors.csv", FRIDAY_DUE)
    assert arrears(conn, entity_id, FRIDAY_DUE, calls_path=tmp_path / "calls.csv") == ()
    saturday = (due + timedelta(days=1)).isoformat()
    _assert_stage(conn, entity_id, tmp_path, saturday, 0, "none")
    _assert_stage(conn, entity_id, tmp_path, _on(due, 1), 1, "first_reminder")
    _assert_stage(conn, entity_id, tmp_path, _on(due, 4), 4, "first_reminder")
    _assert_stage(conn, entity_id, tmp_path, _on(due, 5), 5, "second_reminder")
    _assert_stage(conn, entity_id, tmp_path, _on(due, 9), 9, "second_reminder")
    _assert_stage(conn, entity_id, tmp_path, _on(due, 10), 10, "gp_escalation")


def test_a_stage_letter_is_stored_once(conn: sqlite3.Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def boom(*_args: object, **_kwargs: object) -> str:
        calls.append("called")
        raise RuntimeError("down")

    _silence(monkeypatch, "test-key")
    monkeypatch.setattr("agents.chaser_writer._request_wording", boom)
    entity_id = _entity(conn)
    _write_investors(tmp_path / "investors.csv", ["INV-01", "INV-02"])
    _write_calls(
        tmp_path / "calls.csv",
        [("INV-01", "REF-01"), ("INV-02", "REF-02")],
        DUE,
    )
    _post_call(conn, tmp_path / "investors.csv", DUE)
    as_of = _on(date.fromisoformat(DUE), 1)
    first = run_chasing(conn, entity_id, as_of, calls_path=tmp_path / "calls.csv")
    assert calls == ["called"]
    assert [action.letter_stored for action in first.actions] == [True, True]
    assert {action.model for action in first.actions} == {"none"}
    stored = conn.execute("SELECT stage, ai_model FROM chasers ORDER BY investor_id").fetchall()
    assert [(row["stage"], row["ai_model"]) for row in stored] == [
        ("first_reminder", "none"),
        ("first_reminder", "none"),
    ]
    second = run_chasing(conn, entity_id, as_of, calls_path=tmp_path / "calls.csv")
    assert calls == ["called"]
    assert [action.letter_stored for action in second.actions] == [False, False]
    assert conn.execute("SELECT COUNT(*) AS n FROM chasers").fetchone()["n"] == 2
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            """
            INSERT INTO chasers (
                entity_id, investor_id, call_reference, stage, as_of_date,
                letter_text, ai_model, recorded_at
            ) VALUES (?, 'INV-01', 'REF-01', 'first_reminder', ?, 'Again', 'none', 'now')
            """,
            (entity_id, as_of),
        )
    conn.rollback()
    letter_id = conn.execute("SELECT id FROM chasers LIMIT 1").fetchone()["id"]
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("UPDATE chasers SET letter_text = 'Changed' WHERE id = ?", (letter_id,))
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("DELETE FROM chasers WHERE id = ?", (letter_id,))


def test_checker_rejects_a_bad_letter_and_stores_a_good_one(
    conn: sqlite3.Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _silence(monkeypatch, "")
    entity_id = _entity(conn)
    _write_investors(tmp_path / "investors.csv", ["INV-01"])
    _write_calls(tmp_path / "calls.csv", [("INV-01", "REF-01")], DUE)
    _post_call(conn, tmp_path / "investors.csv", DUE)
    as_of = _on(date.fromisoformat(DUE), 1)
    wording = write_chaser_wording(FUND, "first_reminder")
    assert wording.model == "none"
    line = arrears(conn, entity_id, as_of, calls_path=tmp_path / "calls.csv")[0]
    account = "Fictional Custodian Test Bank, account TEST-POCKET, BIC FAKEUSXX, USD"
    correct = fill_letter(wording.template, letter_values(line, FUND, account))
    assert check_letter(
        conn,
        entity_id,
        investor_id="INV-01",
        call_reference="REF-01",
        due_date=DUE,
        as_of_date=as_of,
        template=wording.template,
        letter_text=correct,
        calls_path=tmp_path / "calls.csv",
    ).agrees
    wrong = correct.replace("100.00", "99.00")
    wrong_check = check_letter(
        conn,
        entity_id,
        investor_id="INV-01",
        call_reference="REF-01",
        due_date=DUE,
        as_of_date=as_of,
        template=wording.template,
        letter_text=wrong,
        calls_path=tmp_path / "calls.csv",
    )
    assert wrong_check.agrees is False
    assert any("do not match the ledger" in reason for reason in wrong_check.reasons)
    extra = check_letter(
        conn,
        entity_id,
        investor_id="INV-01",
        call_reference="REF-01",
        due_date=DUE,
        as_of_date=as_of,
        template=wording.template + "Batch 42.\n",
        letter_text=correct + "Batch 42.\n",
        calls_path=tmp_path / "calls.csv",
    )
    assert extra.agrees is False
    assert any("42" in reason for reason in extra.reasons)
    banned = check_letter(
        conn,
        entity_id,
        investor_id="INV-01",
        call_reference="REF-01",
        due_date=DUE,
        as_of_date=as_of,
        template=wording.template.replace("a reminder", "a default reminder"),
        letter_text=correct.replace("a reminder", "a default reminder"),
        calls_path=tmp_path / "calls.csv",
    )
    assert banned.agrees is False
    assert any("default" in reason for reason in banned.reasons)
    missing = check_letter(
        conn,
        entity_id,
        investor_id="INV-01",
        call_reference="REF-01",
        due_date=DUE,
        as_of_date=as_of,
        template=wording.template,
        letter_text=correct.replace("TEST-POCKET", ""),
        calls_path=tmp_path / "calls.csv",
    )
    assert missing.agrees is False
    assert any("receiving account" in reason for reason in missing.reasons)
    assert conn.execute("SELECT COUNT(*) AS n FROM chasers").fetchone()["n"] == 0

    def bad_number(_fund: str, _stage: str) -> ChaserWording:
        return ChaserWording(wording.template + "Batch 42.\n", "gemini-3.8-flash")

    def bad_word(_fund: str, _stage: str) -> ChaserWording:
        return ChaserWording(
            wording.template.replace("a reminder", "a default reminder"),
            "gemini-3.8-flash",
        )

    assert run_chasing(
        conn, entity_id, as_of, writer=bad_number, calls_path=tmp_path / "calls.csv"
    ).actions[0].letter_stored is False
    assert run_chasing(
        conn, entity_id, as_of, writer=bad_word, calls_path=tmp_path / "calls.csv"
    ).actions[0].letter_stored is False
    assert conn.execute("SELECT COUNT(*) AS n FROM chasers").fetchone()["n"] == 0
    stored = run_chasing(conn, entity_id, as_of, calls_path=tmp_path / "calls.csv")
    assert stored.actions[0].letter_stored is True
    text = conn.execute("SELECT letter_text FROM chasers").fetchone()["letter_text"]
    assert "TEST-POCKET" in text
    assert DUE in text
    assert "REF-01" in text
    assert check_letter(
        conn,
        entity_id,
        investor_id="INV-01",
        call_reference="REF-01",
        due_date=DUE,
        as_of_date=as_of,
        template=wording.template,
        letter_text=text,
        calls_path=tmp_path / "calls.csv",
    ).agrees


def test_a_held_payment_is_not_chased(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    entity_id = _book(
        conn,
        tmp_path,
        payer_name="Jordan Otherpayer",
        reference="REF-01",
        amount="100.00",
    )
    as_of = _on(date.fromisoformat(DUE), 1)
    rows = arrears(conn, entity_id, as_of, calls_path=tmp_path / "calls.csv")
    assert len(rows) == 1
    assert rows[0].stage == "do_not_chase_payment_held"
    assert rows[0].outstanding_cents == 10_000
    result = run_chasing(conn, entity_id, as_of, calls_path=tmp_path / "calls.csv")
    assert result.actions[0].letter_stored is False
    assert conn.execute("SELECT COUNT(*) AS n FROM chasers").fetchone()["n"] == 0
    later = run_chasing(conn, entity_id, _on(date.fromisoformat(DUE), 10), calls_path=tmp_path / "calls.csv")
    assert later.actions[0].stage == "do_not_chase_payment_held"
    assert later.actions[0].letter_stored is False
    assert _defaults(conn) == []
    assert "do_not_chase_payment_held" not in " ".join(
        row["letter_text"] for row in conn.execute("SELECT letter_text FROM chasers")
    )


def test_unmatched_suspense_equal_to_outstanding_is_flagged(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    entity_id = _book(conn, tmp_path, reference="WRONG-REF", amount="100.00")
    early = arrears(conn, entity_id, _on(date.fromisoformat(DUE), 1), calls_path=tmp_path / "calls.csv")
    assert len(early) == 1
    assert early[0].possible_unidentified_payment is True
    assert early[0].stage == "first_reminder"
    as_of = _on(date.fromisoformat(DUE), 10)
    result = run_chasing(conn, entity_id, as_of, calls_path=tmp_path / "calls.csv")
    assert result.actions[0].letter_stored is False
    assert result.actions[0].possible_unidentified_payment is True
    defaults = _defaults(conn)
    assert len(defaults) == 1
    assert "Escalated to GP for decision. Default interest: TO CONFIRM per fund agreement." in defaults[0]["reason"]
    assert "Possible unidentified payment matches the outstanding amount." in defaults[0]["reason"]
    assert conn.execute("SELECT COUNT(*) AS n FROM chasers").fetchone()["n"] == 0


def test_gp_escalation_records_one_exception_and_no_letter(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    entity_id = _entity(conn)
    _write_investors(tmp_path / "investors.csv", ["INV-01"])
    _write_calls(tmp_path / "calls.csv", [("INV-01", "REF-01")], DUE)
    _post_call(conn, tmp_path / "investors.csv", DUE)
    as_of = _on(date.fromisoformat(DUE), 10)
    result = run_chasing(conn, entity_id, as_of, calls_path=tmp_path / "calls.csv")
    assert result.actions[0].stage == "gp_escalation"
    assert result.actions[0].letter_stored is False
    assert result.actions[0].weekdays_overdue == 10
    defaults = _defaults(conn)
    assert len(defaults) == 1
    assert defaults[0]["status"] == "open"
    assert defaults[0]["owner"] == "operations"
    assert defaults[0]["investor_id"] == "INV-01"
    assert defaults[0]["reason"] == (
        "Outstanding 100.00 USD on REF-01, 10 weekdays overdue. "
        "Escalated to GP for decision. Default interest: TO CONFIRM per fund agreement."
    )
    assert conn.execute("SELECT COUNT(*) AS n FROM chasers").fetchone()["n"] == 0
    run_chasing(conn, entity_id, as_of, calls_path=tmp_path / "calls.csv")
    assert len(_defaults(conn)) == 1
    assert conn.execute(
        "SELECT COUNT(*) AS n FROM exceptions WHERE exception_type = 'potential_default'"
    ).fetchone()["n"] == 1


def test_gp_decision_needs_a_named_gp_and_posts_nothing(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    entity_id = _entity(conn)
    _write_investors(tmp_path / "investors.csv", ["INV-01"])
    _write_calls(tmp_path / "calls.csv", [("INV-01", "REF-01")], DUE)
    _post_call(conn, tmp_path / "investors.csv", DUE)
    as_of = _on(date.fromisoformat(DUE), 10)
    run_chasing(conn, entity_id, as_of, calls_path=tmp_path / "calls.csv")
    journal_before = _journal_counts(conn)
    proofs_before = conn.execute("SELECT COUNT(*) AS n FROM proof_of_work").fetchone()["n"]
    exceptions_before = conn.execute("SELECT COUNT(*) AS n FROM exceptions").fetchone()["n"]
    with pytest.raises(ValueError):
        record_gp_default_decision(conn, entity_id, "INV-01", "REF-01", "extend", "  ")
    with pytest.raises((TypeError, ValueError)):
        record_gp_default_decision(conn, entity_id, "INV-01", "REF-01", "extend", None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        record_gp_default_decision(conn, entity_id, "INV-01", "REF-01", "maybe", GP)
    assert _journal_counts(conn) == journal_before
    assert conn.execute("SELECT COUNT(*) AS n FROM proof_of_work").fetchone()["n"] == proofs_before
    assert conn.execute("SELECT COUNT(*) AS n FROM exceptions").fetchone()["n"] == exceptions_before
    assert _defaults(conn)[0]["status"] == "open"
    proof_id = record_gp_default_decision(conn, entity_id, "INV-01", "REF-01", "extend", GP)
    assert _journal_counts(conn) == journal_before
    proof = conn.execute(
        "SELECT agent_name, approver, result, ai_model FROM proof_of_work WHERE id = ?",
        (proof_id,),
    ).fetchone()
    assert proof["agent_name"] == "chaser"
    assert proof["approver"] == GP
    assert proof["result"] == "extend"
    assert proof["ai_model"] == "none"
    latest = _defaults(conn)
    assert len(latest) == 1
    assert latest[0]["status"] == "resolved"
    assert latest[0]["supersedes_id"] is not None
    assert GP in latest[0]["reason"]
    assert "extend" in latest[0]["reason"]
    assert conn.execute("SELECT COUNT(*) AS n FROM journal_entries").fetchone()["n"] == journal_before[0]


def test_usd_50_reaches_gp_escalation_on_both_calls(conn: sqlite3.Connection) -> None:
    post_cash(conn)
    row = conn.execute(
        "SELECT id FROM entities WHERE name = ?",
        ("Fictional Larkspur Test Fund I",),
    ).fetchone()
    entity_id = int(row["id"])
    expected = (
        ("2026-03-16", "USD-C1-50"),
        ("2026-06-15", "USD-C2-50"),
    )
    for due_date, reference in expected:
        as_of = _on(date.fromisoformat(due_date), 10)
        matches = [
            item
            for item in arrears(conn, entity_id, as_of)
            if item.investor_id == "USD-50" and item.due_date == due_date
        ]
        assert len(matches) == 1
        assert matches[0].call_reference == reference
        assert matches[0].stage == "gp_escalation"
        assert matches[0].weekdays_overdue == 10
        assert matches[0].amount_paid_cents == 0
        assert matches[0].outstanding_cents == matches[0].amount_called_cents


def test_chasing_agents_refuse_the_answer_key(conn: sqlite3.Connection, tmp_path: Path) -> None:
    for name in ("arrears.py", "chaser_writer.py", "chaser_checker.py", "chasing.py"):
        source = (ROOT / "agents" / name).read_text(encoding="utf-8")
        assert "answer_key.csv" in source
        assert "answer key" in source
    key = tmp_path / "answer_key.csv"
    key.write_text("case_id\n", encoding="utf-8")
    entity_id = _entity(conn)
    with pytest.raises(RuntimeError, match="answer key"):
        arrears(conn, entity_id, _on(date.fromisoformat(DUE), 1), calls_path=key)
    with pytest.raises(RuntimeError, match="answer key"):
        run_chasing(conn, entity_id, _on(date.fromisoformat(DUE), 1), calls_path=key)


def _assert_stage(
    conn: sqlite3.Connection,
    entity_id: int,
    tmp_path: Path,
    as_of: str,
    weekdays: int,
    stage: str,
) -> None:
    rows = arrears(conn, entity_id, as_of, calls_path=tmp_path / "calls.csv")
    assert len(rows) == 1
    assert rows[0].weekdays_overdue == weekdays
    assert rows[0].stage == stage


def _on(due: date, weekdays: int) -> str:
    return _weekdays_after(due, weekdays).isoformat()


def _defaults(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return [
        row
        for row in open_exceptions(conn)
        if row["exception_type"] == "potential_default"
    ]


def _journal_counts(conn: sqlite3.Connection) -> tuple[int, int]:
    entries = conn.execute("SELECT COUNT(*) AS n FROM journal_entries").fetchone()["n"]
    lines = conn.execute("SELECT COUNT(*) AS n FROM journal_lines").fetchone()["n"]
    return int(entries), int(lines)


def _silence(monkeypatch: pytest.MonkeyPatch, api_key: str) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", api_key)
    monkeypatch.setattr("agents.chaser_writer.load_dotenv", lambda *_args, **_kwargs: None)


def _entity(conn: sqlite3.Connection) -> int:
    entity_id = create_entity(conn, name=FUND, entity_type="fund", base_currency="USD")
    record_call_settings(conn, entity_id, fund_name=FUND)
    record_cash_settings(conn, entity_id, fund_name=FUND)
    record_chase_settings(conn, entity_id)
    record_receiving_account(
        conn,
        entity_id,
        fund_name=FUND,
        bank_name="Fictional Custodian Test Bank",
        account_number="TEST-POCKET",
        bic="FAKEUSXX",
        currency="USD",
    )
    return entity_id


def _book(
    conn: sqlite3.Connection,
    tmp_path: Path,
    *,
    payer_name: str | None = None,
    reference: str = "REF-01",
    amount: str = "100.00",
    value_date: str = DUE,
) -> int:
    entity_id = _entity(conn)
    _write_investors(tmp_path / "investors.csv", ["INV-01"])
    _write_calls(tmp_path / "calls.csv", [("INV-01", "REF-01")], DUE)
    _post_call(conn, tmp_path / "investors.csv", DUE)
    _write_camt(
        tmp_path / "camt.xml",
        [_payment("NTRY-1", amount, reference, value_date, payer_name=payer_name)],
    )
    process_statement(conn, tmp_path / "camt.xml", calls_path=tmp_path / "calls.csv")
    return entity_id


def _post_call(conn: sqlite3.Connection, investors_path: Path, due_date: str) -> None:
    result = run_capital_call(
        conn,
        fund_name=FUND,
        call_number=1,
        call_percent=10,
        purpose=PURPOSE,
        due_date=due_date,
        notice_date=NOTICE,
        gp_approver=GP,
        investors_path=investors_path,
    )
    assert result.status == "posted", result.detail


def _post_slipped_receipt(conn: sqlite3.Connection, entity_id: int) -> None:
    bank = _account_id(conn, entity_id, "Bank")
    suspense = _account_id(conn, entity_id, "Cash suspense")
    receivable = _account_id(conn, entity_id, "SLIP-01 capital call receivable")
    post_entry(
        conn,
        entity_id=entity_id,
        entry_date=DUE,
        description=f"Cash received NTRY-SLIP from {INVESTOR} on {LATE_VALUE}",
        made_by="test",
        lines=[
            JournalLine(account_id=bank, debit=10_000, credit=0),
            JournalLine(account_id=suspense, debit=0, credit=10_000),
        ],
    )
    post_entry(
        conn,
        entity_id=entity_id,
        entry_date=DUE,
        description=f"Apply NTRY-SLIP to SLIP-01 capital call due {DUE}",
        made_by="test",
        lines=[
            JournalLine(account_id=suspense, debit=10_000, credit=0),
            JournalLine(account_id=receivable, debit=0, credit=10_000),
        ],
    )


def _account_id(conn: sqlite3.Connection, entity_id: int, name: str) -> int:
    row = conn.execute(
        "SELECT id FROM accounts WHERE entity_id = ? AND name = ?",
        (entity_id, name),
    ).fetchone()
    assert row is not None
    return int(row["id"])


def _write_investors(path: Path, investor_ids: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("investor_id", "fund_name", "currency", "name", "commitment"),
        )
        writer.writeheader()
        for investor_id in investor_ids:
            writer.writerow(
                {
                    "investor_id": investor_id,
                    "fund_name": FUND,
                    "currency": "USD",
                    "name": INVESTOR,
                    "commitment": "1000.00",
                }
            )


def _write_calls(path: Path, rows: list[tuple[str, str]], due_date: str) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "call_id",
                "fund_name",
                "currency",
                "due_date",
                "investor_id",
                "investor_name",
                "commitment",
                "amount_due",
                "payment_reference",
            ),
        )
        writer.writeheader()
        for investor_id, reference in rows:
            writer.writerow(
                {
                    "call_id": "POCKET-C1",
                    "fund_name": FUND,
                    "currency": "USD",
                    "due_date": due_date,
                    "investor_id": investor_id,
                    "investor_name": INVESTOR,
                    "commitment": "1000.00",
                    "amount_due": "100.00",
                    "payment_reference": reference,
                }
            )


def _payment(
    entry_ref: str,
    amount: str,
    reference: str,
    value_date: str,
    *,
    payer_name: str | None = None,
) -> dict[str, str]:
    return {
        "entry_ref": entry_ref,
        "amount": amount,
        "payer_name": INVESTOR if payer_name is None else payer_name,
        "reference": reference,
        "value_date": value_date,
    }


def _write_camt(path: Path, payments: list[dict[str, str]]) -> None:
    entries = []
    for payment in payments:
        entries.append(
            f"""
      <Ntry>
        <NtryRef>{payment["entry_ref"]}</NtryRef>
        <Amt Ccy="USD">{payment["amount"]}</Amt>
        <CdtDbtInd>CRDT</CdtDbtInd>
        <ValDt><Dt>{payment["value_date"]}</Dt></ValDt>
        <BkTxCd><Domn><Cd>PMNT</Cd><Fmly>
          <Cd>RCDT</Cd><SubFmlyCd>DMCT</SubFmlyCd>
        </Fmly></Domn></BkTxCd>
        <NtryDtls><TxDtls>
          <Refs><EndToEndId>{payment["reference"]}</EndToEndId></Refs>
          <RltdPties><Dbtr><Nm>{payment["payer_name"]}</Nm>
            <PstlAdr><Ctry>US</Ctry></PstlAdr></Dbtr></RltdPties>
          <RltdAgts><DbtrAgt><FinInstnId>
            <Nm>Fictional US Test Bank</Nm>
            <PstlAdr><Ctry>US</Ctry></PstlAdr>
          </FinInstnId></DbtrAgt></RltdAgts>
        </TxDtls></NtryDtls>
      </Ntry>"""
        )
    path.write_text(
        f"""<?xml version="1.0" encoding="utf-8"?>
<Document xmlns="{NS}">
  <BkToCstmrStmt>
    <Stmt>
      <Id>STMT-1</Id>
      <Acct>
        <Id><Othr><Id>TEST-POCKET</Id></Othr></Id>
        <Ccy>USD</Ccy>
        <Nm>{FUND}</Nm>
      </Acct>
      {"".join(entries)}
    </Stmt>
  </BkToCstmrStmt>
</Document>
""",
        encoding="utf-8",
    )
