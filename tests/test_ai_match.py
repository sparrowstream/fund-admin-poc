"""Prove an AI proposal is verified by code before cash leaves suspense.

Gemini is mocked. These tests do not call the network. One test reads
data/test/answer_key.csv to feed the mock. The agents are not given that file.
"""

from __future__ import annotations

import csv
import json
import sqlite3
from datetime import date, timedelta
from pathlib import Path

import pytest

from agents.ai_matcher import run_ai_matching
from agents.match_proposer import propose_match
from agents.match_verifier import UnmatchedPayment, verify_match
from agents.suspense_check import suspense_check
from ledger.db import connect
from ledger.exceptions import open_exceptions
from agents.match_proposer import MatchProposal
from scripts.demo_cash import run as post_cash
from tests.test_cash import (
    DUE,
    INVESTOR,
    _book,
    _lines,
    _net,
    _payment,
    _post_call,
    _write_calls,
    _write_camt,
    _write_investors,
    _write_sanctions,
)
from agents.cash_matcher import process_statement

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "test"
MODEL = "fake-match-model"


@pytest.fixture
def conn(tmp_path: Path):
    connection = connect(tmp_path / "fund.db")
    yield connection
    connection.close()


def test_correct_proposal_is_verified_and_applied(
    conn: sqlite3.Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entity_id, _result = _book(
        conn,
        tmp_path,
        payer_name="  avery quilltest  ",
        reference="WRONG",
        payment_reference="REF-01",
    )
    currency = verify_match(
        conn,
        entity_id,
        UnmatchedPayment(
            entry_ref="NTRY-1",
            amount_cents=10_000,
            currency="EUR",
            value_date=DUE,
            payer_name=INVESTOR,
            payer_country="US",
            payer_bank_name="Fictional US Test Bank",
            payer_bank_country="US",
            payment_method="credit_transfer",
            reference="WRONG",
            exception_id=1,
        ),
        investor_id="INV-01",
        call_reference="REF-01",
        investors_path=tmp_path / "investors.csv",
        calls_path=tmp_path / "calls.csv",
    )
    assert currency.passed is False
    assert any(check.name == "currency" and not check.passed for check in currency.checks)
    assert _apply_count(conn, "NTRY-1") == 0

    _silence_gemini(monkeypatch)
    monkeypatch.setattr(
        "agents.match_proposer._request_proposal",
        lambda api_key, model, prompt: json.dumps(
            {
                "investor_id": "INV-01",
                "call_reference": "REF-01",
                "reason": "The payer and the amount match this call.",
            }
        ),
    )
    attempts = _match(conn, entity_id, tmp_path)
    assert len(attempts) == 1
    attempt = attempts[0]
    assert attempt.verified is True
    assert attempt.applied is True
    assert attempt.held is False
    assert attempt.late is False
    assert attempt.model == MODEL
    assert attempt.investor_id == "INV-01"
    assert attempt.call_reference == "REF-01"
    assert _net(conn, "INV-01 capital call receivable", entity_id) == (10_000, 10_000)
    assert _net(conn, "Cash suspense", entity_id) == (10_000, 10_000)
    apply_id = _apply_id(conn, "NTRY-1")
    assert _lines(conn, apply_id) == [
        ("Cash suspense", 10_000, 0),
        ("INV-01 capital call receivable", 0, 10_000),
    ]
    row = _latest(conn, "NTRY-1", "unmatched")
    assert row["status"] == "resolved"
    assert row["reason"] == (
        "Matched by AI proposal and verified by code to INV-01 REF-01."
    )
    check = suspense_check(conn, entity_id, DUE)
    assert check.items == ()
    assert check.passed is True
    proofs = _proofs(conn)
    assert len(proofs) == 1
    assert proofs[0]["agent_name"] == "match-proposer"
    assert proofs[0]["ai_model"] == MODEL
    assert proofs[0]["result"] == "applied"
    stored = json.loads(proofs[0]["inputs"])
    assert stored["proposal"]["investor_id"] == "INV-01"
    assert stored["payment"]["payer_name"].casefold() == "avery quilltest"
    checks = json.loads(proofs[0]["checks_run"])
    assert {item["name"] for item in checks} >= {
        "investor",
        "call_reference",
        "currency",
        "amount",
        "payer_name",
    }
    assert all(item["passed"] for item in checks)


@pytest.mark.parametrize(
    "kind",
    ["wrong_investor", "wrong_call", "wrong_amount", "closed_call", "payer_name"],
)
def test_bad_proposal_is_rejected_and_nothing_is_posted(
    conn: sqlite3.Connection,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    entity_id, entry_ref, investor_id, call_reference = _rejection_case(conn, tmp_path, kind)
    _patch_proposal(monkeypatch, investor_id, call_reference)
    attempts = _match(conn, entity_id, tmp_path)
    assert len(attempts) == 1
    assert attempts[0].entry_ref == entry_ref
    assert attempts[0].verified is False
    assert attempts[0].applied is False
    assert attempts[0].held is False
    assert attempts[0].model == MODEL
    assert _apply_count(conn, entry_ref) == 0
    suspense_debit, suspense_credit = _net(conn, "Cash suspense", entity_id)
    assert suspense_credit > suspense_debit
    reason = _latest(conn, entry_ref, "unmatched")["reason"]
    assert _latest(conn, entry_ref, "unmatched")["status"] == "open"
    if kind == "wrong_investor":
        assert "investor:" in reason
    elif kind == "wrong_call":
        assert "call_reference:" in reason
    elif kind == "wrong_amount":
        assert "amount:" in reason
    elif kind == "closed_call":
        assert "call_reference:" in reason
        assert "amount:" in reason
    else:
        assert "payer_name:" in reason
        assert "amount:" not in reason
    assert len(_proofs(conn)) == 1
    assert _proofs(conn)[0]["ai_model"] == MODEL
    assert _proofs(conn)[0]["result"] == "rejected"


def test_no_api_key_proposes_nothing(
    conn: sqlite3.Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entity_id, _result = _book(conn, tmp_path, reference="WRONG", payment_reference="REF-01")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setattr("agents.match_proposer.load_dotenv", lambda *args, **kwargs: False)

    def explode(api_key: str, model: str, prompt: str) -> str:
        raise AssertionError("Gemini must not be called when there is no key.")

    monkeypatch.setattr("agents.match_proposer._request_proposal", explode)
    attempts = _match(conn, entity_id, tmp_path)
    assert len(attempts) == 1
    assert attempts[0].model == "none"
    assert attempts[0].investor_id is None
    assert attempts[0].applied is False
    assert attempts[0].verified is False
    assert _apply_count(conn, "NTRY-1") == 0
    assert _net(conn, "Cash suspense", entity_id) == (0, 10_000)
    assert _proofs(conn)[0]["ai_model"] == "none"
    assert _proofs(conn)[0]["result"] == "no_proposal"
    assert len(_proofs(conn)) == 1


def test_invalid_json_proposes_nothing(
    conn: sqlite3.Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entity_id, _result = _book(conn, tmp_path, reference="WRONG", payment_reference="REF-01")
    _silence_gemini(monkeypatch)
    monkeypatch.setattr(
        "agents.match_proposer._request_proposal",
        lambda api_key, model, prompt: "this is not json",
    )
    attempts = _match(conn, entity_id, tmp_path)
    assert attempts[0].model == "none"
    assert attempts[0].applied is False
    assert attempts[0].investor_id is None
    assert _apply_count(conn, "NTRY-1") == 0
    assert _proofs(conn)[0]["ai_model"] == "none"
    assert len(_proofs(conn)) == 1

    monkeypatch.setattr(
        "agents.match_proposer._request_proposal",
        lambda api_key, model, prompt: '{"investor_id": null}',
    )
    # The first attempt left the exception open, so a second run asks again.
    again = propose_match(
        UnmatchedPayment(
            entry_ref="NTRY-1",
            amount_cents=10_000,
            currency="USD",
            value_date=DUE,
            payer_name=INVESTOR,
            payer_country="US",
            payer_bank_name="Bank",
            payer_bank_country="US",
            payment_method="credit_transfer",
            reference="WRONG",
            exception_id=1,
        ),
        (),
    )
    assert again.model == MODEL
    assert again.proposed is False
    assert again.investor_id is None


def test_running_twice_does_not_apply_a_payment_twice(
    conn: sqlite3.Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entity_id, _result = _book(conn, tmp_path, reference="WRONG", payment_reference="REF-01")
    _patch_proposal(monkeypatch, "INV-01", "REF-01")
    first = _match(conn, entity_id, tmp_path)
    assert first[0].applied is True
    second = _match(conn, entity_id, tmp_path)
    assert second == ()
    assert _apply_count(conn, "NTRY-1") == 1
    assert _net(conn, "INV-01 capital call receivable", entity_id) == (10_000, 10_000)


def test_second_payment_for_the_same_call_stays_in_suspense(
    conn: sqlite3.Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entity_id = _two_payments(conn, tmp_path, ("NTRY-1", "100.00", "WRONG-1"), ("NTRY-2", "100.00", "WRONG-2"))
    _patch_proposal(monkeypatch, "INV-01", "REF-01")
    attempts = _match(conn, entity_id, tmp_path)
    assert [(item.entry_ref, item.applied, item.verified) for item in attempts] == [
        ("NTRY-1", True, True),
        ("NTRY-2", False, False),
    ]
    assert "amount:" in _latest(conn, "NTRY-2", "unmatched")["reason"]
    assert _latest(conn, "NTRY-2", "unmatched")["status"] == "open"
    assert _apply_count(conn, "NTRY-1") == 1
    assert _apply_count(conn, "NTRY-2") == 0
    assert _net(conn, "INV-01 capital call receivable", entity_id) == (10_000, 10_000)
    assert _net(conn, "Cash suspense", entity_id) == (10_000, 20_000)
    proofs = _proofs(conn)
    assert len(proofs) == 2
    assert {row["ai_model"] for row in proofs} == {MODEL}
    assert [row["result"] for row in proofs] == ["applied", "rejected"]


def test_late_verified_payment_is_applied_and_marked_late(
    conn: sqlite3.Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    late_date = (date.fromisoformat(DUE) + timedelta(days=10)).isoformat()
    entity_id, _result = _book(
        conn,
        tmp_path,
        reference="WRONG",
        payment_reference="REF-01",
        value_date=late_date,
    )
    _patch_proposal(monkeypatch, "INV-01", "REF-01")
    attempts = _match(conn, entity_id, tmp_path)
    assert attempts[0].applied is True
    assert attempts[0].late is True
    assert attempts[0].held is False
    assert _net(conn, "Cash suspense", entity_id) == (10_000, 10_000)
    rows = [row for row in open_exceptions(conn, payment_ref="NTRY-1") if row["exception_type"] == "late"]
    assert len(rows) == 1
    assert rows[0]["owner"] == "operations"
    assert rows[0]["status"] == "open"
    assert "Marked late" in rows[0]["reason"]
    assert "Chase" not in rows[0]["reason"]


def test_flagged_verified_payment_stays_in_suspense_as_held(
    conn: sqlite3.Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entity_id, _result = _book(conn, tmp_path, reference="WRONG", payment_reference="REF-01")
    sanctions = _write_sanctions(tmp_path / "sanctions.csv", [(INVESTOR, "ZZ")])
    _patch_proposal(monkeypatch, "INV-01", "REF-01")
    attempts = run_ai_matching(
        conn,
        entity_id,
        investors_path=tmp_path / "investors.csv",
        calls_path=tmp_path / "calls.csv",
        statement_paths=[tmp_path / "camt.xml"],
        sanctions_path=sanctions,
    )
    assert len(attempts) == 1
    assert attempts[0].verified is True
    assert attempts[0].applied is False
    assert attempts[0].held is True
    assert _apply_count(conn, "NTRY-1") == 0
    assert _net(conn, "Cash suspense", entity_id) == (0, 10_000)
    assert _net(conn, "INV-01 capital call receivable", entity_id) == (10_000, 0)
    unmatched = _latest(conn, "NTRY-1", "unmatched")
    assert unmatched["status"] == "resolved"
    assert unmatched["reason"] == (
        "Identified by AI proposal and verified by code as INV-01 REF-01; "
        "now held pending review."
    )
    held = _latest(conn, "NTRY-1", "sanctions_match")
    assert held["status"] == "open"
    assert held["owner"] == "compliance"
    check = suspense_check(conn, entity_id, DUE)
    assert check.passed is True
    assert len(check.items) == 1
    item = check.items[0]
    assert item.payment_ref == "NTRY-1"
    assert item.reason == "held pending review"
    assert item.exception_type == "sanctions_match"
    assert item.owner == "compliance"
    assert item.investor_id == "INV-01"
    assert item.amount_cents == 10_000
    assert check.total_cents == check.balance_cents == 10_000


def test_each_attempt_writes_one_proof_with_the_model(
    conn: sqlite3.Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_investors(
        tmp_path / "investors.csv",
        [("INV-01", INVESTOR, "1000.00"), ("INV-02", "Blake Quilltest", "2000.00")],
    )
    _write_calls(
        tmp_path / "calls.csv",
        [
            ("INV-01", INVESTOR, "1000.00", "100.00", "REF-01"),
            ("INV-02", "Blake Quilltest", "2000.00", "200.00", "REF-02"),
        ],
    )
    from tests.test_cash import _entity

    entity_id = _entity(conn)
    _post_call(conn, tmp_path / "investors.csv")
    _write_camt(
        tmp_path / "camt.xml",
        [
            _payment("NTRY-1", "100.00", INVESTOR, "WRONG-1"),
            _payment("NTRY-2", "200.00", "Blake Quilltest", "WRONG-2"),
        ],
    )
    process_statement(
        conn,
        tmp_path / "camt.xml",
        calls_path=tmp_path / "calls.csv",
    )

    def fake(payment: UnmatchedPayment, open_calls: tuple) -> MatchProposal:
        if payment.entry_ref == "NTRY-1":
            return MatchProposal("INV-01", "REF-01", "first", MODEL)
        return MatchProposal("INV-02", "REF-02", "second", MODEL)

    monkeypatch.setattr("agents.ai_matcher.propose_match", fake)
    attempts = _match(conn, entity_id, tmp_path)
    assert [(item.entry_ref, item.applied, item.model) for item in attempts] == [
        ("NTRY-1", True, MODEL),
        ("NTRY-2", True, MODEL),
    ]
    proofs = _proofs(conn)
    assert len(proofs) == len(attempts) == 2
    assert {row["agent_name"] for row in proofs} == {"match-proposer"}
    assert {row["ai_model"] for row in proofs} == {MODEL}
    assert [row["result"] for row in proofs] == ["applied", "applied"]


def test_answer_key_matches_clear_the_six_unmatched_payments(
    conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The mock returns the investor and call from the answer key. The agents do not read it."""
    results = post_cash(conn)
    calls = {
        (row["call_id"], row["investor_id"]): row["payment_reference"]
        for row in csv.DictReader((DATA / "calls.csv").open(encoding="utf-8", newline=""))
    }
    wanted: dict[str, tuple[str, str]] = {}
    with (DATA / "answer_key.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["case_type"] != "wrong_reference":
                continue
            wanted[row["payment_entry_ref"]] = (
                row["investor_id"],
                calls[(row["call_id"], row["investor_id"])],
            )
    assert len(wanted) == 6

    def fake(payment: UnmatchedPayment, open_calls: tuple) -> MatchProposal:
        investor_id, reference = wanted[payment.entry_ref]
        return MatchProposal(investor_id, reference, "test double", MODEL)

    def explode(api_key: str, model: str, prompt: str) -> str:
        raise AssertionError("Gemini must not be called.")

    monkeypatch.setattr("agents.match_proposer._request_proposal", explode)
    monkeypatch.setattr("agents.ai_matcher.propose_match", fake)
    attempts = []
    for result in results:
        attempts.extend(run_ai_matching(conn, result.entity_id))
    assert len(attempts) == 6
    assert all(item.verified and item.applied and not item.held and not item.late for item in attempts)
    assert {item.model for item in attempts} == {MODEL}
    assert {item.entry_ref for item in attempts} == set(wanted)
    proofs = _proofs(conn)
    assert len(proofs) == 6
    assert {row["ai_model"] for row in proofs} == {MODEL}
    open_unmatched = [
        row
        for row in open_exceptions(conn)
        if row["exception_type"] == "unmatched" and row["status"] == "open"
    ]
    assert open_unmatched == []
    for result in results:
        check = suspense_check(conn, result.entity_id, "2026-12-07")
        assert check.passed is True
        assert check.total_cents == check.balance_cents
        assert check.items
        assert {item.reason for item in check.items} == {"held pending review"}
        assert all(item.exception_type != "unmatched" for item in check.items)


def test_match_agents_refuse_the_answer_key(conn: sqlite3.Connection, tmp_path: Path) -> None:
    for name in ("match_proposer.py", "match_verifier.py", "ai_matcher.py"):
        source = (ROOT / "agents" / name).read_text(encoding="utf-8")
        assert "answer_key.csv" in source
        assert "answer key" in source
    key = tmp_path / "answer_key.csv"
    key.write_text("case_id\n", encoding="utf-8")
    entity_id, _result = _book(conn, tmp_path, reference="WRONG", payment_reference="REF-01")
    with pytest.raises(RuntimeError, match="answer key"):
        run_ai_matching(conn, entity_id, calls_path=key)


def _match(conn: sqlite3.Connection, entity_id: int, tmp_path: Path):
    return run_ai_matching(
        conn,
        entity_id,
        investors_path=tmp_path / "investors.csv",
        calls_path=tmp_path / "calls.csv",
        statement_paths=[tmp_path / "camt.xml"],
    )


def _silence_gemini(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.setenv("GEMINI_MODEL", MODEL)
    monkeypatch.setattr("agents.match_proposer.load_dotenv", lambda *args, **kwargs: False)


def _patch_proposal(monkeypatch: pytest.MonkeyPatch, investor_id: str, call_reference: str) -> None:
    def fake(payment: UnmatchedPayment, open_calls: tuple) -> MatchProposal:
        return MatchProposal(investor_id, call_reference, "mocked", MODEL)

    monkeypatch.setattr("agents.ai_matcher.propose_match", fake)


def _rejection_case(
    conn: sqlite3.Connection, tmp_path: Path, kind: str
) -> tuple[int, str, str, str]:
    if kind == "wrong_investor":
        entity_id, _result = _book(conn, tmp_path, reference="WRONG", payment_reference="REF-01")
        return entity_id, "NTRY-1", "INV-99", "REF-01"
    if kind == "wrong_call":
        entity_id, _result = _book(conn, tmp_path, reference="WRONG", payment_reference="REF-01")
        return entity_id, "NTRY-1", "INV-01", "NO-SUCH-CALL"
    if kind == "wrong_amount":
        entity_id, _result = _book(
            conn, tmp_path, amount="90.00", reference="WRONG", payment_reference="REF-01"
        )
        return entity_id, "NTRY-1", "INV-01", "REF-01"
    if kind == "payer_name":
        entity_id, _result = _book(
            conn,
            tmp_path,
            payer_name="Lumen Croft Testpayer",
            reference="WRONG",
            payment_reference="REF-01",
        )
        return entity_id, "NTRY-1", "INV-01", "REF-01"
    if kind == "closed_call":
        entity_id = _two_payments(
            conn,
            tmp_path,
            ("NTRY-1", "100.00", "REF-01"),
            ("NTRY-2", "100.00", "WRONG"),
        )
        return entity_id, "NTRY-2", "INV-01", "REF-01"
    raise AssertionError(kind)


def _two_payments(
    conn: sqlite3.Connection,
    tmp_path: Path,
    first: tuple[str, str, str],
    second: tuple[str, str, str],
) -> int:
    from tests.test_cash import _entity

    entity_id = _entity(conn)
    _write_investors(tmp_path / "investors.csv", [("INV-01", INVESTOR, "1000.00")])
    _write_calls(
        tmp_path / "calls.csv",
        [("INV-01", INVESTOR, "1000.00", "100.00", "REF-01")],
    )
    _post_call(conn, tmp_path / "investors.csv")
    _write_camt(
        tmp_path / "camt.xml",
        [
            _payment(first[0], first[1], INVESTOR, first[2]),
            _payment(second[0], second[1], INVESTOR, second[2]),
        ],
    )
    process_statement(conn, tmp_path / "camt.xml", calls_path=tmp_path / "calls.csv")
    return entity_id


def _latest(conn: sqlite3.Connection, entry_ref: str, exception_type: str) -> sqlite3.Row:
    rows = [
        row
        for row in open_exceptions(conn, payment_ref=entry_ref)
        if row["exception_type"] == exception_type
    ]
    assert rows, exception_type
    return rows[-1]


def _apply_count(conn: sqlite3.Connection, entry_ref: str) -> int:
    prefix = f"Apply {entry_ref} to "
    row = conn.execute(
        """
        SELECT COUNT(*) AS n FROM journal_entries
        WHERE substr(description, 1, ?) = ?
        """,
        (len(prefix), prefix),
    ).fetchone()
    return int(row["n"])


def _apply_id(conn: sqlite3.Connection, entry_ref: str) -> int:
    prefix = f"Apply {entry_ref} to "
    row = conn.execute(
        """
        SELECT id FROM journal_entries
        WHERE substr(description, 1, ?) = ?
        """,
        (len(prefix), prefix),
    ).fetchone()
    assert row is not None
    return int(row["id"])


def _proofs(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        """
        SELECT agent_name, task_type, inputs, checks_run, result, ai_model
        FROM proof_of_work
        WHERE task_type = 'ai_match'
        ORDER BY id
        """
    ).fetchall()
