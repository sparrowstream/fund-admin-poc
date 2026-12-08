"""Prove a capital call is checked, approved, and only then posted."""

from __future__ import annotations

import ast
import csv
import sqlite3
from pathlib import Path

import pytest

from agents import call_maker
from agents.call_checker import check
from agents.call_maker import propose
from agents.call_types import InvestorAmount
from agents.capital_call import run_capital_call
from ledger import (
    JournalLine,
    connect,
    create_account,
    create_entity,
    post_entry,
    record_test_fund_call_settings,
)
from ledger.exceptions import open_exceptions
from ledger.settings import record_call_settings

ROOT = Path(__file__).resolve().parent.parent
NOTICE = "2026-03-02"
DUE = "2026-03-16"
TOO_SOON = "2026-03-13"
PURPOSE = "Fictional test investment"
GP = "Greer Testpartner"


@pytest.fixture
def conn(tmp_path: Path):
    connection = connect(tmp_path / "fund.db")
    yield connection
    connection.close()


def test_amounts_total_exactly_to_the_call(conn: sqlite3.Connection, tmp_path: Path) -> None:
    path = _write_investors(
        tmp_path,
        "Fictional Pocket Test Fund",
        [
            ("INV-03", "Casey Quilltest", "3.34"),
            ("INV-01", "Avery Quilltest", "3.33"),
            ("INV-02", "Blake Quilltest", "3.33"),
        ],
    )
    _fund(conn, "Fictional Pocket Test Fund")
    proposal = propose(
        conn,
        fund_name="Fictional Pocket Test Fund",
        call_percent=10,
        purpose=PURPOSE,
        due_date=DUE,
        notice_date=NOTICE,
        investors_path=path,
    )

    assert proposal.accepted
    assert proposal.call_total_cents == 100
    assert sum(line.amount_cents for line in proposal.lines) == proposal.call_total_cents
    # The spare cent follows investor id, not the order of the file.
    assert [(line.investor_id, line.amount_cents) for line in proposal.lines] == [
        ("INV-01", 34),
        ("INV-02", 33),
        ("INV-03", 33),
    ]
    report = check(conn, proposal)
    assert report.agrees
    assert report.reasons == ()


def test_real_investor_file_call_adds_up(conn: sqlite3.Connection) -> None:
    _fund(conn, "Fictional Larkspur Test Fund I")
    proposal = propose(
        conn,
        fund_name="Fictional Larkspur Test Fund I",
        call_percent=10,
        purpose=PURPOSE,
        due_date=DUE,
        notice_date=NOTICE,
    )

    assert proposal.investors_path.endswith("investors.csv")
    assert proposal.accepted
    assert len(proposal.lines) == 50
    assert sum(line.amount_cents for line in proposal.lines) == proposal.call_total_cents
    commitments = _commitments(ROOT / "data" / "test" / "investors.csv", proposal.fund_name)
    assert proposal.call_total_cents == sum(commitments) * 10 // 100
    assert check(conn, proposal).agrees


def test_call_over_25_percent_or_beyond_unfunded_is_refused(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    path = _write_investors(
        tmp_path,
        "Fictional Pocket Test Fund",
        [("INV-01", "Avery Quilltest", "1000.00"), ("INV-02", "Blake Quilltest", "1000.00")],
    )
    entity_id = _fund(conn, "Fictional Pocket Test Fund")
    too_large = run_capital_call(
        conn,
        fund_name="Fictional Pocket Test Fund",
        call_number=1,
        call_percent=26,
        purpose=PURPOSE,
        due_date=DUE,
        notice_date=NOTICE,
        gp_approver=GP,
        investors_path=path,
    )
    assert too_large.status == "refused"
    assert too_large.entry_ids == ()
    assert "25" in too_large.detail
    assert _count(conn, "journal_entries") == 0

    _draw_down(conn, entity_id, "INV-01", 90_000)
    _draw_down(conn, entity_id, "INV-02", 90_000)
    drawn = _count(conn, "journal_entries")
    beyond = run_capital_call(
        conn,
        fund_name="Fictional Pocket Test Fund",
        call_number=1,
        call_percent=20,
        purpose=PURPOSE,
        due_date=DUE,
        notice_date=NOTICE,
        gp_approver=GP,
        investors_path=path,
    )
    assert beyond.status == "refused"
    assert "unfunded" in beyond.detail
    assert _count(conn, "journal_entries") == drawn


def test_short_notice_is_refused(conn: sqlite3.Connection, tmp_path: Path) -> None:
    path = _write_investors(
        tmp_path,
        "Fictional Pocket Test Fund",
        [("INV-01", "Avery Quilltest", "1000.00")],
    )
    _fund(conn, "Fictional Pocket Test Fund")
    result = run_capital_call(
        conn,
        fund_name="Fictional Pocket Test Fund",
        call_number=1,
        call_percent=10,
        purpose=PURPOSE,
        due_date=TOO_SOON,
        notice_date=NOTICE,
        gp_approver=GP,
        investors_path=path,
    )
    assert result.status == "refused"
    assert "business days" in result.detail
    assert _count(conn, "journal_entries") == 0


def test_checker_catches_an_altered_maker_amount(
    conn: sqlite3.Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write_investors(
        tmp_path,
        "Fictional Pocket Test Fund",
        [
            ("INV-01", "Avery Quilltest", "3.33"),
            ("INV-02", "Blake Quilltest", "3.33"),
            ("INV-03", "Casey Quilltest", "3.34"),
        ],
    )
    _fund(conn, "Fictional Pocket Test Fund")
    proposal = propose(
        conn,
        fund_name="Fictional Pocket Test Fund",
        call_percent=10,
        purpose=PURPOSE,
        due_date=DUE,
        notice_date=NOTICE,
        investors_path=path,
    )
    altered = proposal.lines[0]
    tampered = type(proposal)(
        **{
            **proposal.__dict__,
            "lines": (
                InvestorAmount(
                    investor_id=altered.investor_id,
                    investor_name=altered.investor_name,
                    commitment_cents=altered.commitment_cents,
                    amount_cents=altered.amount_cents + 1,
                ),
            )
            + proposal.lines[1:],
        }
    )
    report = check(conn, tampered)
    assert report.agrees is False
    assert any(
        altered.investor_id in reason and "recomputed" in reason for reason in report.reasons
    )

    original = call_maker.propose

    def tamper(connection: sqlite3.Connection, **kwargs: object):
        made = original(connection, **kwargs)
        first = made.lines[0]
        return type(made)(
            **{
                **made.__dict__,
                "accepted": True,
                "reasons": (),
                "lines": (
                    InvestorAmount(
                        investor_id=first.investor_id,
                        investor_name=first.investor_name,
                        commitment_cents=first.commitment_cents,
                        amount_cents=first.amount_cents + 1,
                    ),
                )
                + made.lines[1:],
            }
        )

    monkeypatch.setattr(call_maker, "propose", tamper)
    result = run_capital_call(
        conn,
        fund_name="Fictional Pocket Test Fund",
        call_number=1,
        call_percent=10,
        purpose=PURPOSE,
        due_date=DUE,
        notice_date=NOTICE,
        gp_approver=GP,
        investors_path=path,
    )
    assert result.status == "exception"
    assert result.check is not None and result.check.agrees is False
    assert result.entry_ids == ()
    assert _count(conn, "journal_entries") == 0


def test_nothing_is_posted_without_gp_approval(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    path = _pocket(tmp_path)
    _fund(conn, "Fictional Pocket Test Fund")
    missing = run_capital_call(
        conn,
        fund_name="Fictional Pocket Test Fund",
        call_number=1,
        call_percent=10,
        purpose=PURPOSE,
        due_date=DUE,
        notice_date=NOTICE,
        gp_approver=None,
        investors_path=path,
    )
    blank = run_capital_call(
        conn,
        fund_name="Fictional Pocket Test Fund",
        call_number=1,
        call_percent=10,
        purpose=PURPOSE,
        due_date=DUE,
        notice_date=NOTICE,
        gp_approver="none",
        investors_path=path,
    )
    assert missing.status == "exception"
    assert blank.status == "exception"
    assert "approval" in missing.detail
    assert missing.entry_ids == ()
    assert blank.entry_ids == ()
    assert _count(conn, "journal_entries") == 0
    assert _count(conn, "accounts") == 0


def test_successful_call_posts_and_records_each_step(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    path = _pocket(tmp_path)
    entity_id = _fund(conn, "Fictional Pocket Test Fund")
    result = run_capital_call(
        conn,
        fund_name="Fictional Pocket Test Fund",
        call_number=1,
        call_percent=10,
        purpose=PURPOSE,
        due_date=DUE,
        notice_date=NOTICE,
        gp_approver=GP,
        investors_path=path,
    )

    assert result.status == "posted"
    assert result.check is not None and result.check.agrees
    assert len(result.entry_ids) == 1
    posted = _count(conn, "journal_entries")
    assert posted == 1
    lines = conn.execute(
        """
        SELECT account.name AS name, journal_lines.debit, journal_lines.credit
        FROM journal_lines
        JOIN accounts AS account ON account.id = journal_lines.account_id
        WHERE journal_lines.journal_entry_id = ?
        ORDER BY journal_lines.id
        """,
        (result.entry_ids[0],),
    ).fetchall()
    assert [(row["name"], row["debit"], row["credit"]) for row in lines] == [
        ("INV-01 capital call receivable", 10_000, 0),
        ("INV-01 called capital", 0, 10_000),
    ]
    entry = conn.execute(
        "SELECT entity_id, made_by FROM journal_entries WHERE id = ?",
        (result.entry_ids[0],),
    ).fetchone()
    assert entry["entity_id"] == entity_id
    assert entry["made_by"] == "capital-call-workflow"

    proofs = conn.execute(
        """
        SELECT task_type, result, ai_model, approver
        FROM proof_of_work
        WHERE task_id = ?
        ORDER BY id
        """,
        (result.task_id,),
    ).fetchall()
    assert [(row["task_type"], row["result"]) for row in proofs] == [
        ("capital_call_maker", "proposed"),
        ("capital_call_checker", "agree"),
        ("capital_call_approval", "approved"),
        ("capital_call_posting", "posted"),
    ]
    assert {row["ai_model"] for row in proofs} == {"none"}
    assert proofs[2]["approver"] == GP
    assert proofs[3]["approver"] == GP


def test_the_same_call_posts_once(conn: sqlite3.Connection, tmp_path: Path) -> None:
    path = _pocket(tmp_path)
    _fund(conn, "Fictional Pocket Test Fund")
    first = run_capital_call(
        conn,
        fund_name="Fictional Pocket Test Fund",
        call_number=1,
        call_percent=10,
        purpose=PURPOSE,
        due_date=DUE,
        notice_date=NOTICE,
        gp_approver=GP,
        investors_path=path,
    )
    posted = _count(conn, "journal_entries")
    second = run_capital_call(
        conn,
        fund_name="Fictional Pocket Test Fund",
        call_number=1,
        call_percent=10,
        purpose=PURPOSE,
        due_date=DUE,
        notice_date=NOTICE,
        gp_approver=GP,
        investors_path=path,
    )
    another = run_capital_call(
        conn,
        fund_name="Fictional Pocket Test Fund",
        call_number=2,
        call_percent=10,
        purpose=PURPOSE,
        due_date="2026-06-15",
        notice_date="2026-06-01",
        gp_approver=GP,
        investors_path=path,
    )

    assert first.status == "posted"
    assert len(first.entry_ids) == posted
    assert second.status == "exception"
    assert second.entry_ids == ()
    assert "already posted" in second.detail
    assert _count(conn, "journal_entries") == posted + len(another.entry_ids)
    assert another.status == "posted"
    rows = open_exceptions(conn)
    assert len(rows) == 1
    assert rows[0]["exception_type"] == "duplicate_call"
    assert rows[0]["owner"] == "operations"
    assert rows[0]["status"] == "open"
    assert rows[0]["investor_id"] is None
    assert rows[0]["payment_ref"] is None
    assert "Call 1" in rows[0]["reason"]


def test_test_funds_get_the_three_call_settings(conn: sqlite3.Connection) -> None:
    record_test_fund_call_settings(conn)
    record_test_fund_call_settings(conn)
    rows = conn.execute(
        """
        SELECT entities.name AS fund, fund_settings.setting_name, fund_settings.value,
               fund_settings.effective_date, fund_settings.source_document_reference
        FROM fund_settings
        JOIN entities ON entities.id = fund_settings.entity_id
        ORDER BY entities.name, fund_settings.setting_name
        """
    ).fetchall()
    assert [(row["fund"], row["setting_name"], row["value"]) for row in rows] == [
        ("Fictional Bramble Test Fund I", "call_limit", "unfunded_commitment"),
        ("Fictional Bramble Test Fund I", "default_interest_rate", "TO CONFIRM"),
        ("Fictional Bramble Test Fund I", "first_reminder_business_days", "1"),
        ("Fictional Bramble Test Fund I", "gp_escalation_business_days", "10"),
        ("Fictional Bramble Test Fund I", "maximum_call_percent", "25"),
        ("Fictional Bramble Test Fund I", "minimum_notice_business_days", "10"),
        ("Fictional Bramble Test Fund I", "receiving_account_number", "TEST-COLLECTION-GBP"),
        ("Fictional Bramble Test Fund I", "receiving_bank_bic", "FAKEGBXX"),
        ("Fictional Bramble Test Fund I", "receiving_bank_currency", "GBP"),
        ("Fictional Bramble Test Fund I", "receiving_bank_name", "Fictional Custodian Test Bank"),
        ("Fictional Bramble Test Fund I", "second_reminder_business_days", "5"),
        ("Fictional Larkspur Test Fund I", "call_limit", "unfunded_commitment"),
        ("Fictional Larkspur Test Fund I", "default_interest_rate", "TO CONFIRM"),
        ("Fictional Larkspur Test Fund I", "first_reminder_business_days", "1"),
        ("Fictional Larkspur Test Fund I", "gp_escalation_business_days", "10"),
        ("Fictional Larkspur Test Fund I", "maximum_call_percent", "25"),
        ("Fictional Larkspur Test Fund I", "minimum_notice_business_days", "10"),
        ("Fictional Larkspur Test Fund I", "receiving_account_number", "TEST-COLLECTION-USD"),
        ("Fictional Larkspur Test Fund I", "receiving_bank_bic", "FAKEUSXX"),
        ("Fictional Larkspur Test Fund I", "receiving_bank_currency", "USD"),
        ("Fictional Larkspur Test Fund I", "receiving_bank_name", "Fictional Custodian Test Bank"),
        ("Fictional Larkspur Test Fund I", "second_reminder_business_days", "5"),
    ]
    assert all(row["effective_date"] == "2026-01-01" for row in rows)
    chase_names = {
        "default_interest_rate",
        "first_reminder_business_days",
        "gp_escalation_business_days",
        "second_reminder_business_days",
    }
    for row in rows:
        if str(row["setting_name"]).startswith("receiving_"):
            assert "collection account" in row["source_document_reference"]
        elif row["setting_name"] in chase_names:
            assert (
                row["source_document_reference"]
                == "TEST-LPA (placeholder, to confirm per fund agreement)"
            )
        else:
            assert "Fictional test LPA" in row["source_document_reference"]
    setting_id = conn.execute("SELECT id FROM fund_settings LIMIT 1").fetchone()["id"]
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute(
            "UPDATE fund_settings SET value = '1' WHERE id = ?",
            (setting_id,),
        )


def test_checker_does_not_use_the_maker_module() -> None:
    source = (ROOT / "agents" / "call_checker.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module != "agents.call_maker"
        elif isinstance(node, ast.Import):
            assert all("call_maker" not in alias.name for alias in node.names)
    assert "answer_key.csv" in source


def test_agents_refuse_to_read_the_answer_key(conn: sqlite3.Connection, tmp_path: Path) -> None:
    _fund(conn, "Fictional Pocket Test Fund")
    answer_key = tmp_path / "answer_key.csv"
    answer_key.write_text("investor_id\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="answer key"):
        propose(
            conn,
            fund_name="Fictional Pocket Test Fund",
            call_percent=10,
            purpose=PURPOSE,
            due_date=DUE,
            notice_date=NOTICE,
            investors_path=answer_key,
        )


def _fund(conn: sqlite3.Connection, name: str, currency: str = "USD") -> int:
    entity_id = create_entity(conn, name=name, entity_type="fund", base_currency=currency)
    record_call_settings(conn, entity_id, fund_name=name)
    return entity_id


def _pocket(tmp_path: Path) -> Path:
    return _write_investors(
        tmp_path,
        "Fictional Pocket Test Fund",
        [("INV-01", "Avery Quilltest", "1000.00")],
    )


def _write_investors(
    tmp_path: Path, fund_name: str, people: list[tuple[str, str, str]]
) -> Path:
    path = tmp_path / "investors.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("investor_id", "fund_name", "currency", "name", "commitment"),
        )
        writer.writeheader()
        for investor_id, name, commitment in people:
            writer.writerow(
                {
                    "investor_id": investor_id,
                    "fund_name": fund_name,
                    "currency": "USD",
                    "name": name,
                    "commitment": commitment,
                }
            )
    return path


def _commitments(path: Path, fund_name: str) -> list[int]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row["fund_name"] == fund_name
        ]
    amounts = []
    for row in rows:
        whole, frac = row["commitment"].split(".")
        amounts.append(int(whole) * 100 + int(frac))
    return amounts


def _draw_down(conn: sqlite3.Connection, entity_id: int, investor_id: str, cents: int) -> None:
    receivable = create_account(
        conn, f"{investor_id} capital call receivable", entity_id=entity_id, currency="USD"
    )
    called = create_account(
        conn, f"{investor_id} called capital", entity_id=entity_id, currency="USD"
    )
    post_entry(
        conn,
        entity_id=entity_id,
        entry_date="2026-02-01",
        description=f"Earlier call for {investor_id}",
        made_by="capital-call-workflow",
        lines=[
            JournalLine(account_id=receivable, debit=cents, credit=0),
            JournalLine(account_id=called, debit=0, credit=cents),
        ],
    )


def _count(conn: sqlite3.Connection, table: str) -> int:
    if table not in {"journal_entries", "accounts", "journal_lines", "proof_of_work"}:
        raise ValueError(table)
    return int(conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()["n"])
