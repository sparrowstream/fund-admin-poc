"""Prove cash is booked to suspense, matched, and checked before it reaches an investor.

These tests do not call an AI model. Two tests read data/test/answer_key.csv:
one checks the planted cases, and one checks that every other payment is
paid in full and on time. The agents are not given that file.
"""

from __future__ import annotations

import csv
import sqlite3
from datetime import date, timedelta
from pathlib import Path

import pytest

from agents.capital_call import run_capital_call
from agents.cash_matcher import process_statement
from agents.payment_checks import SanctionEntry, load_sanctions, name_score, screen
from agents.statement_reader import read_statement
from agents.suspense_check import suspense_check
from ledger import (
    JournalLine,
    connect,
    create_account,
    create_entity,
    post_entry,
    record_cash_settings,
    record_exception,
    record_setting,
)
from ledger.exceptions import change_exception_status, open_exceptions
from ledger.settings import (
    HIGH_RISK_COUNTRIES,
    SANCTIONED_COUNTRIES,
    SANCTIONS_MATCH_THRESHOLD,
    TEST_FUNDS,
    record_call_settings,
    setting_value,
)
from scripts.demo_cash import run

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "test"
NS = "urn:iso:std:iso:20022:tech:xsd:camt.053.001.02"
FUND = "Fictional Pocket Test Fund"
NOTICE = "2026-03-02"
DUE = "2026-03-16"
PURPOSE = "Fictional test investment"
GP = "Greer Testpartner"
INVESTOR = "Avery Quilltest"

PLANTED = {
    "late_one_week",
    "late_one_month",
    "short_payment",
    "wrong_reference",
    "planted_default",
    "third_party_payer",
    "high_risk_country_bank",
    "sanctions_name_match",
    "overpayment_refund_request",
    "unusual_payment_method",
}


@pytest.fixture
def conn(tmp_path: Path):
    connection = connect(tmp_path / "fund.db")
    yield connection
    connection.close()


def test_reader_reads_camt_payment_fields() -> None:
    usd = read_statement(DATA / "camt053_USD.xml")
    assert usd.account_id == "TEST-COLLECTION-USD"
    assert usd.account_name == "Fictional Larkspur Test Fund I"
    assert usd.currency == "USD"
    assert len(usd.payments) == 98
    assert all(payment.direction == "incoming" for payment in usd.payments)
    first = usd.payments[0]
    assert first.entry_ref == "NTRY-USD-C1-01"
    assert first.amount_cents == 60_000_000
    assert first.currency == "USD"
    assert first.value_date == "2026-03-16"
    assert first.payer_name == "Avery Quilltest"
    assert first.payer_country == "BE"
    assert first.payer_bank_name == "Fictional BE Test Bank"
    assert first.payer_bank_country == "BE"
    assert first.payment_method == "credit_transfer"
    assert first.reference == "USD-C1-01"
    assert len([payment for payment in usd.payments if payment.payer_name == "Quorin Vale Testperson"]) == 1
    assert len([payment for payment in usd.payments if payment.payer_bank_country == "ZZ"]) == 1

    gbp = read_statement(DATA / "camt053_GBP.xml")
    assert gbp.account_name == "Fictional Bramble Test Fund I"
    assert gbp.currency == "GBP"
    assert len(gbp.payments) == 100
    cheques = [payment for payment in gbp.payments if payment.payment_method == "cheque"]
    assert len(cheques) == 1
    assert cheques[0].entry_ref == "NTRY-GBP-C1-15"
    assert cheques[0].amount_cents == 35_000_000
    assert cheques[0].reference == "GBP-C1-15"
    assert cheques[0].payer_name == "Gray Driftwoodtest"
    assert cheques[0].payer_bank_country == "NZ"


def test_suspense_postings_balance(conn: sqlite3.Connection, tmp_path: Path) -> None:
    entity_id = _entity(conn)
    people = [
        ("INV-01", "Avery Quilltest"),
        ("INV-02", "Blake Quilltest"),
        ("INV-03", "Casey Quilltest"),
        ("INV-04", "Drew Quilltest"),
        ("INV-05", "Eden Quilltest"),
    ]
    _write_investors(tmp_path / "investors.csv", [(investor_id, name, "1000.00") for investor_id, name in people])
    _write_calls(
        tmp_path / "calls.csv",
        [
            (investor_id, name, "1000.00", "100.00", f"REF-0{index}")
            for index, (investor_id, name) in enumerate(people, start=1)
        ],
    )
    _post_call(conn, tmp_path / "investors.csv")
    statement = _write_camt(
        tmp_path / "camt.xml",
        [
            _payment("NTRY-1", "100.00", "Avery Quilltest", "REF-01"),
            _payment("NTRY-2", "90.00", "Blake Quilltest", "REF-02"),
            _payment("NTRY-3", "125.00", "Casey Quilltest", "REF-03"),
            _payment("NTRY-4", "40.00", "Drew Quilltest", "NOPE-04"),
            _payment("NTRY-5", "100.00", "Lumen Croft Testpayer", "REF-05"),
        ],
    )
    result = process_statement(conn, statement, calls_path=tmp_path / "calls.csv")

    by_ref = {item.entry_ref: item.outcome for item in result.outcomes}
    assert by_ref == {
        "NTRY-1": "paid_in_full",
        "NTRY-2": "short",
        "NTRY-3": "over",
        "NTRY-4": "unmatched",
        "NTRY-5": "held",
    }
    _assert_entries_balance(conn)
    # 455.00 received. Suspense is cleared for the 100 paid in full, the 90
    # short, and the full 125 overpayment. 40 unmatched and 100 held remain.
    assert _net(conn, "Bank", entity_id) == (45_500, 0)
    assert _net(conn, "Cash suspense", entity_id) == (31_500, 45_500)
    assert _net(conn, "INV-02 capital call receivable", entity_id) == (10_000, 9_000)
    assert _net(conn, "INV-03 capital call receivable", entity_id) == (10_000, 10_000)
    assert _net(conn, "INV-03 overpayment payable", entity_id) == (0, 2_500)
    assert _net(conn, "INV-04 capital call receivable", entity_id) == (10_000, 0)
    assert _net(conn, "INV-05 capital call receivable", entity_id) == (10_000, 0)
    over = next(item for item in result.outcomes if item.entry_ref == "NTRY-3")
    assert over.applied_cents == 10_000
    assert over.suspense_cents == 0
    full = next(item for item in result.outcomes if item.entry_ref == "NTRY-1")
    assert full.receipt_entry_id < (full.apply_entry_id or 0)
    types = {row["exception_type"] for row in open_exceptions(conn, entity_id=entity_id)}
    assert types == {"short_payment", "overpayment", "unmatched", "third_party_payer"}


def test_paid_in_full_clears_the_receivable(conn: sqlite3.Connection, tmp_path: Path) -> None:
    entity_id, result = _book(conn, tmp_path)
    outcome = result.outcomes[0]
    assert outcome.outcome == "paid_in_full"
    assert outcome.applied_cents == 10_000
    assert outcome.suspense_cents == 0
    assert outcome.late is False
    assert _lines(conn, outcome.receipt_entry_id) == [
        ("Bank", 10_000, 0),
        ("Cash suspense", 0, 10_000),
    ]
    assert _lines(conn, outcome.apply_entry_id) == [
        ("Cash suspense", 10_000, 0),
        ("INV-01 capital call receivable", 0, 10_000),
    ]
    assert _net(conn, "Cash suspense", entity_id) == (10_000, 10_000)
    assert _net(conn, "INV-01 capital call receivable", entity_id) == (10_000, 10_000)
    assert open_exceptions(conn, entity_id=entity_id) == []
    proofs = _proofs(conn, "cash-NTRY-1")
    assert [row["task_type"] for row in proofs] == [
        "cash_receipt",
        "payment_check",
        "payment_check",
        "payment_check",
        "payment_check",
        "cash_match",
    ]
    assert {row["ai_model"] for row in proofs} == {"none"}
    assert [row["result"] for row in proofs if row["task_type"] == "payment_check"] == ["pass"] * 4
    assert proofs[-1]["result"] == "paid_in_full"

    again = process_statement(conn, tmp_path / "camt.xml", calls_path=tmp_path / "calls.csv")
    assert again.outcomes == ()
    assert _net(conn, "Bank", entity_id) == (10_000, 0)


def test_short_payment_leaves_the_rest_outstanding(conn: sqlite3.Connection, tmp_path: Path) -> None:
    entity_id, result = _book(conn, tmp_path, amount="90.00")
    outcome = result.outcomes[0]
    assert outcome.outcome == "short"
    assert outcome.applied_cents == 9_000
    assert outcome.suspense_cents == 0
    assert _net(conn, "INV-01 capital call receivable", entity_id) == (10_000, 9_000)
    assert _net(conn, "Cash suspense", entity_id) == (9_000, 9_000)
    rows = open_exceptions(conn, payment_ref="NTRY-1")
    assert [(row["exception_type"], row["owner"]) for row in rows] == [("short_payment", "operations")]
    assert "shortfall" in rows[0]["reason"]


def test_overpayment_moves_the_excess_to_a_payable(conn: sqlite3.Connection, tmp_path: Path) -> None:
    entity_id, result = _book(conn, tmp_path, amount="125.00")
    outcome = result.outcomes[0]
    assert outcome.outcome == "over"
    assert outcome.applied_cents == 10_000
    assert outcome.suspense_cents == 0
    assert _net(conn, "Bank", entity_id) == (12_500, 0)
    assert _net(conn, "Cash suspense", entity_id) == (12_500, 12_500)
    receivable_debit, receivable_credit = _net(conn, "INV-01 capital call receivable", entity_id)
    assert receivable_debit == 10_000
    assert receivable_credit == 10_000
    assert receivable_credit <= receivable_debit
    assert _net(conn, "INV-01 overpayment payable", entity_id) == (0, 2_500)
    assert _lines(conn, outcome.apply_entry_id) == [
        ("Cash suspense", 12_500, 0),
        ("INV-01 capital call receivable", 0, 10_000),
        ("INV-01 overpayment payable", 0, 2_500),
    ]
    _assert_entries_balance(conn)
    rows = open_exceptions(conn, payment_ref="NTRY-1")
    assert [(row["exception_type"], row["owner"]) for row in rows] == [("overpayment", "operations")]
    assert rows[0]["reason"] == (
        "Payment exceeds the amount due by 25.00 USD. "
        "The amount due was applied. The excess was moved to "
        "INV-01 overpayment payable pending a refund or carry-forward decision."
    )
    check = suspense_check(conn, entity_id, DUE)
    assert check.passed
    assert check.items == ()
    assert check.total_cents == 0
    assert check.balance_cents == 0


def test_late_payment_is_applied_and_marked_late(conn: sqlite3.Connection, tmp_path: Path) -> None:
    late_date = (date.fromisoformat(DUE) + timedelta(days=10)).isoformat()
    entity_id, result = _book(conn, tmp_path, value_date=late_date)
    outcome = result.outcomes[0]
    assert outcome.outcome == "late"
    assert outcome.late is True
    assert outcome.applied_cents == 10_000
    assert _net(conn, "INV-01 capital call receivable", entity_id) == (10_000, 10_000)
    rows = open_exceptions(conn, payment_ref="NTRY-1")
    assert [(row["exception_type"], row["owner"]) for row in rows] == [("late", "operations")]
    assert "Marked late" in rows[0]["reason"]
    assert "Chase" not in rows[0]["reason"]


def test_month_late_payment_asks_operations_to_chase(conn: sqlite3.Connection, tmp_path: Path) -> None:
    late_date = (date.fromisoformat(DUE) + timedelta(days=35)).isoformat()
    _entity_id, result = _book(conn, tmp_path, value_date=late_date)
    assert result.outcomes[0].outcome == "late"
    assert result.outcomes[0].applied_cents == 10_000
    rows = open_exceptions(conn, payment_ref="NTRY-1")
    assert rows[0]["exception_type"] == "late"
    assert "Chase the investor" in rows[0]["reason"]


def test_unmatched_reference_stays_in_suspense(conn: sqlite3.Connection, tmp_path: Path) -> None:
    entity_id, result = _book(conn, tmp_path, reference="ref-01", payment_reference="REF-01")
    outcome = result.outcomes[0]
    assert outcome.outcome == "unmatched"
    assert outcome.investor_id is None
    assert outcome.applied_cents == 0
    assert outcome.suspense_cents == 10_000
    assert outcome.apply_entry_id is None
    assert _net(conn, "Cash suspense", entity_id) == (0, 10_000)
    assert _net(conn, "INV-01 capital call receivable", entity_id) == (10_000, 0)
    rows = open_exceptions(conn, payment_ref="NTRY-1")
    assert [(row["exception_type"], row["owner"], row["investor_id"]) for row in rows] == [
        ("unmatched", "operations", None)
    ]
    assert "manual matching" in rows[0]["reason"]
    check = suspense_check(conn, entity_id, DUE)
    assert check.passed
    assert check.total_cents == 10_000
    assert check.balance_cents == 10_000
    assert [
        (item.payment_ref, item.investor_id, item.amount_cents, item.reason, item.owner)
        for item in check.items
    ] == [("NTRY-1", None, 10_000, "unmatched", "operations")]


def test_third_party_payer_is_held_for_the_mlro(conn: sqlite3.Connection, tmp_path: Path) -> None:
    entity_id, result = _book(conn, tmp_path, payer_name="Lumen Croft Testpayer")
    _assert_held(conn, entity_id, result, "third_party_payer", "MLRO")


def test_high_risk_bank_country_is_held_for_compliance(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    sanctions = _write_sanctions(tmp_path / "sanctions.csv", [("Quorin Vale Testperson", "ZZ")])
    entity_id, result = _book(
        conn,
        tmp_path,
        bank_country="ZZ",
        sanctions=sanctions,
    )
    _assert_held(conn, entity_id, result, "high_risk_country", "compliance")
    reason = open_exceptions(conn, payment_ref="NTRY-1")[0]["reason"]
    assert "ZZ" in reason


def test_sanctions_close_name_is_held_and_not_frozen(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    sanctions = _write_sanctions(tmp_path / "sanctions.csv", [("Quorin Vale Testperson", "ZZ")])
    payer = "Quorin Vale Testpersom"
    entity_id, result = _book(
        conn,
        tmp_path,
        investor_name=payer,
        sanctions=sanctions,
    )
    _assert_held(conn, entity_id, result, "sanctions_match", "compliance")
    row = open_exceptions(conn, payment_ref="NTRY-1")[0]
    assert row["status"] == "open"
    assert "potential sanctions match" in row["reason"].lower()
    assert "not frozen" in row["reason"].lower()
    assert "frozen" != row["status"]


def test_sanctions_threshold_is_the_fund_setting(conn: sqlite3.Connection, tmp_path: Path) -> None:
    sanctions = _write_sanctions(tmp_path / "sanctions.csv", [("Quorin Vale Testperson", "ZZ")])
    payer = "Quorin Vale Testpersom"
    score = name_score(payer, "Quorin Vale Testperson")
    assert 85 <= score < 100
    entity_id, result = _book(
        conn,
        tmp_path,
        investor_name=payer,
        sanctions=sanctions,
        threshold=str(score + 1),
    )
    assert result.outcomes[0].outcome == "paid_in_full"
    assert _net(conn, "INV-01 capital call receivable", entity_id) == (10_000, 10_000)

    listed = (SanctionEntry("Quorin Vale Testperson", "Fictional Test Sanctions List", "ZZ", "note"),)
    at_score = screen(
        direction="incoming",
        name=payer,
        bank_name="Fictional US Test Bank",
        country="US",
        bank_country="US",
        sanctions=listed,
        threshold=score,
    )
    above = screen(
        direction="incoming",
        name=payer,
        bank_name="Fictional US Test Bank",
        country="US",
        bank_country="US",
        sanctions=listed,
        threshold=score + 1,
    )
    assert at_score.potential_match
    assert not above.potential_match
    assert at_score.automatic_freeze is False


def test_cheque_is_held_for_review(conn: sqlite3.Connection, tmp_path: Path) -> None:
    entity_id, result = _book(conn, tmp_path, family="RCHQ", subfamily="CCHQ")
    _assert_held(conn, entity_id, result, "payment_method", "operations")
    assert "credit transfer" in open_exceptions(conn, payment_ref="NTRY-1")[0]["reason"]


def test_held_payment_never_reaches_an_investor_account(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    entity_id, result = _book(conn, tmp_path, payer_name="Lumen Croft Testpayer")
    outcome = result.outcomes[0]
    assert outcome.outcome == "held"
    assert outcome.apply_entry_id is None
    assert outcome.applied_cents == 0
    assert _net(conn, "Bank", entity_id) == (10_000, 0)
    assert _net(conn, "Cash suspense", entity_id) == (0, 10_000)
    assert _net(conn, "INV-01 capital call receivable", entity_id) == (10_000, 0)
    applied = conn.execute(
        """
        SELECT COUNT(*) AS n
        FROM journal_entries
        WHERE description LIKE 'Apply %'
        """
    ).fetchone()
    assert int(applied["n"]) == 0
    check = suspense_check(conn, entity_id, DUE)
    assert check.passed
    assert check.total_cents == 10_000
    assert check.balance_cents == 10_000
    assert [
        (item.payment_ref, item.investor_id, item.amount_cents, item.reason, item.owner)
        for item in check.items
    ] == [("NTRY-1", "INV-01", 10_000, "held pending review", "MLRO")]


def test_screen_covers_name_bank_and_country_for_either_direction() -> None:
    listed = (
        SanctionEntry("Quorin Vale Testperson", "Fictional Test Sanctions List", "ZZ", "Fictional"),
    )
    incoming = screen(
        direction="incoming",
        name="Quorin Vale Testperson",
        bank_name="Fictional US Test Bank",
        country="US",
        bank_country="US",
        sanctions=listed,
        threshold=85,
    )
    outgoing = screen(
        direction="outgoing",
        name="Quorin Vale Testperson",
        bank_name="Fictional US Test Bank",
        country="US",
        bank_country="US",
        sanctions=listed,
        threshold=85,
    )
    assert incoming.direction == "incoming"
    assert outgoing.direction == "outgoing"
    assert incoming.potential_match and outgoing.potential_match
    assert incoming.automatic_freeze is False
    assert outgoing.automatic_freeze is False
    assert any(hit.field == "name" for hit in outgoing.hits)

    bank_hit = screen(
        direction="outgoing",
        name="Avery Quilltest",
        bank_name="Quorin Vale Testperson",
        country="US",
        bank_country="US",
        sanctions=listed,
        threshold=85,
    )
    assert any(hit.field == "bank" for hit in bank_hit.hits)

    listed_country_only = screen(
        direction="incoming",
        name="Avery Quilltest",
        bank_name="Fictional US Test Bank",
        country="US",
        bank_country="ZZ",
        sanctions=listed,
        threshold=85,
    )
    assert not listed_country_only.potential_match

    country_hit = screen(
        direction="incoming",
        name="Avery Quilltest",
        bank_name="Fictional US Test Bank",
        country="US",
        bank_country="ZZ",
        sanctions=listed,
        threshold=85,
        sanctioned_countries=("ZZ",),
    )
    assert any(hit.field == "bank_country" for hit in country_hit.hits)

    clear = screen(
        direction="incoming",
        name="Avery Quilltest",
        bank_name="Fictional US Test Bank",
        country="US",
        bank_country="US",
        sanctions=listed,
        threshold=85,
    )
    assert not clear.potential_match
    assert name_score("Vale Quorin Testperson", "Quorin Vale Testperson") >= 85
    with pytest.raises(ValueError, match="incoming or outgoing"):
        screen(
            direction="sideways",
            name="Avery Quilltest",
            bank_name="Fictional US Test Bank",
            country="US",
            bank_country="US",
            sanctions=listed,
            threshold=85,
        )


def test_cash_settings_include_zz_and_the_match_threshold(conn: sqlite3.Connection) -> None:
    from ledger.settings import record_test_fund_call_settings

    record_test_fund_call_settings(conn)
    for fund_name, _currency in TEST_FUNDS:
        entity_id = int(
            conn.execute("SELECT id FROM entities WHERE name = ?", (fund_name,)).fetchone()["id"]
        )
        record_cash_settings(conn, entity_id, fund_name=fund_name)
        record_cash_settings(conn, entity_id, fund_name=fund_name)
        assert setting_value(conn, entity_id, HIGH_RISK_COUNTRIES, "2026-03-16") == "ZZ"
        assert setting_value(conn, entity_id, SANCTIONS_MATCH_THRESHOLD, "2026-03-16") == "85"
        assert setting_value(conn, entity_id, SANCTIONED_COUNTRIES, "2026-03-16") == ""
    count = conn.execute(
        "SELECT COUNT(*) AS n FROM fund_settings WHERE setting_name = ?",
        (HIGH_RISK_COUNTRIES,),
    ).fetchone()
    assert int(count["n"]) == 2


def test_exception_status_change_is_a_new_row(conn: sqlite3.Connection) -> None:
    entity_id = create_entity(
        conn, name="Fictional Pocket Test Fund", entity_type="fund", base_currency="USD"
    )
    first = record_exception(
        conn,
        exception_type="sanctions_match",
        entity_id=entity_id,
        investor_id="INV-01",
        payment_ref="NTRY-1",
        reason="Potential sanctions match. Held for compliance to confirm or clear.",
        owner="compliance",
        status="open",
    )
    second = change_exception_status(
        conn,
        first,
        status="cleared",
        reason="Compliance cleared the match.",
    )
    rows = conn.execute(
        """
        SELECT id, status, reason, owner, investor_id, payment_ref, supersedes_id
        FROM exceptions
        ORDER BY id
        """
    ).fetchall()
    assert [row["status"] for row in rows] == ["open", "cleared"]
    assert rows[0]["id"] == first
    assert rows[1]["id"] == second
    assert rows[1]["supersedes_id"] == first
    assert rows[0]["reason"].startswith("Potential sanctions match")
    assert rows[1]["owner"] == "compliance"
    assert rows[1]["investor_id"] == "INV-01"
    current = open_exceptions(conn, payment_ref="NTRY-1")
    assert [row["id"] for row in current] == [second]
    assert current[0]["status"] == "cleared"

    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("UPDATE exceptions SET status = 'frozen' WHERE id = ?", (first,))
    conn.rollback()
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("DELETE FROM exceptions WHERE id = ?", (first,))
    conn.rollback()
    stored = conn.execute("SELECT status FROM exceptions WHERE id = ?", (first,)).fetchone()
    assert stored["status"] == "open"
    with pytest.raises(ValueError, match="later status"):
        change_exception_status(conn, first, status="confirmed")


def test_cash_agents_refuse_the_answer_key(conn: sqlite3.Connection, tmp_path: Path) -> None:
    for name in (
        "statement_reader.py",
        "cash_matcher.py",
        "payment_checks.py",
        "suspense_check.py",
    ):
        source = (ROOT / "agents" / name).read_text(encoding="utf-8")
        assert "answer_key.csv" in source
        assert "answer key" in source
    key = tmp_path / "answer_key.csv"
    key.write_text("case_id\n", encoding="utf-8")
    dummy = tmp_path / "camt.xml"
    dummy.write_text("<Document></Document>", encoding="utf-8")
    with pytest.raises(RuntimeError, match="answer key"):
        read_statement(key)
    with pytest.raises(RuntimeError, match="answer key"):
        load_sanctions(key)
    with pytest.raises(RuntimeError, match="answer key"):
        process_statement(conn, key)
    with pytest.raises(RuntimeError, match="answer key"):
        process_statement(conn, dummy, calls_path=key)
    with pytest.raises(RuntimeError, match="answer key"):
        process_statement(conn, dummy, sanctions_path=key)


def test_every_planted_case_lands_on_the_expected_outcome(conn: sqlite3.Connection) -> None:
    """The one test that reads the answer key.

    The agents never see that file. It is used here to check that each planted
    case was applied, held, or left outstanding in the way the case describes.
    """
    results = run(conn)
    answers = list(csv.DictReader((DATA / "answer_key.csv").open(encoding="utf-8", newline="")))
    calls = {
        (row["call_id"], row["investor_id"]): row
        for row in csv.DictReader((DATA / "calls.csv").open(encoding="utf-8", newline=""))
    }
    funds = {
        str(row["name"]): int(row["id"])
        for row in conn.execute("SELECT id, name FROM entities")
    }
    by_ref = {item.entry_ref: item for result in results for item in result.outcomes}
    assert {row["case_type"] for row in answers} == PLANTED
    assert answers

    _assert_entries_balance(conn)
    for result in results:
        left = sum(item.suspense_cents for item in result.outcomes)
        suspense_debit, suspense_credit = _net(conn, "Cash suspense", result.entity_id)
        bank_debit, bank_credit = _net(conn, "Bank", result.entity_id)
        assert suspense_credit - suspense_debit == left
        assert bank_debit == sum(item.amount_cents for item in result.outcomes)
        assert bank_credit == 0
        for item in result.outcomes:
            _entry_id, entry_date, receipt = _receipt(conn, item.entry_ref)
            assert receipt == item.amount_cents
            assert entry_date == item.value_date
            assert _apply_cents(conn, item.entry_ref) == item.applied_cents
            assert item.outcome in {
                "paid_in_full",
                "short",
                "over",
                "late",
                "unmatched",
                "held",
            }

    proofs = conn.execute(
        """
        SELECT task_type, ai_model
        FROM proof_of_work
        WHERE task_type IN ('cash_receipt', 'payment_check', 'cash_match')
        """
    ).fetchall()
    payment_count = sum(len(result.outcomes) for result in results)
    assert payment_count == 198
    assert sum(row["task_type"] == "cash_receipt" for row in proofs) == payment_count
    assert sum(row["task_type"] == "payment_check" for row in proofs) == payment_count * 4
    assert sum(row["task_type"] == "cash_match" for row in proofs) == payment_count
    assert {row["ai_model"] for row in proofs} == {"none"}
    assert all(row["status"] != "frozen" for row in open_exceptions(conn))

    for row in answers:
        call = calls[(row["call_id"], row["investor_id"])]
        entity_id = funds[call["fund_name"]]
        due_cents = _cents(row["amount_due"])
        called = _called(conn, entity_id, row["investor_id"], call["due_date"])
        applied = _applied_to_call(conn, entity_id, row["investor_id"], call["due_date"])
        assert called == due_cents
        case_type = row["case_type"]
        if case_type == "planted_default":
            assert row["payment_entry_ref"] == ""
            assert applied == 0
            continue

        paid = _cents(row["amount_paid"])
        item = by_ref[row["payment_entry_ref"]]
        _entry_id, entry_date, receipt = _receipt(conn, item.entry_ref)
        assert receipt == paid
        assert entry_date == row["payment_date"]
        assert _apply_cents(conn, item.entry_ref) == item.applied_cents
        exceptions = open_exceptions(conn, payment_ref=item.entry_ref)
        found = {(exc["exception_type"], exc["owner"]) for exc in exceptions}
        if case_type == "late_one_week":
            assert item.outcome == "late" and item.late
            assert item.applied_cents == paid == due_cents
            assert applied == due_cents
            assert ("late", "operations") in found
            assert all("Chase" not in exc["reason"] for exc in exceptions)
        elif case_type == "late_one_month":
            assert item.outcome == "late" and item.applied_cents == paid == due_cents
            assert applied == due_cents
            assert any(
                exc["exception_type"] == "late" and "Chase the investor" in exc["reason"]
                for exc in exceptions
            )
        elif case_type == "short_payment":
            assert item.outcome == "short"
            assert item.applied_cents == paid < due_cents
            assert applied == paid
            assert called - applied == due_cents - paid
            assert found == {("short_payment", "operations")}
        elif case_type == "wrong_reference":
            assert item.outcome == "unmatched"
            assert item.applied_cents == 0
            assert applied == 0
            assert item.suspense_cents == paid
            assert found == {("unmatched", "operations")}
        elif case_type == "third_party_payer":
            assert item.outcome == "held" and item.applied_cents == 0 and applied == 0
            assert found == {("third_party_payer", "MLRO")}
        elif case_type == "high_risk_country_bank":
            assert item.outcome == "held" and item.applied_cents == 0 and applied == 0
            assert found == {("high_risk_country", "compliance")}
        elif case_type == "sanctions_name_match":
            assert item.outcome == "held" and item.applied_cents == 0 and applied == 0
            assert ("sanctions_match", "compliance") in found
            assert any(
                exc["exception_type"] == "sanctions_match" and "payer name" in exc["reason"]
                for exc in exceptions
            )
            assert all(exc["status"] != "frozen" for exc in exceptions)
            assert any("not frozen" in exc["reason"].lower() for exc in exceptions)
        elif case_type == "overpayment_refund_request":
            assert item.outcome == "over"
            assert item.applied_cents == due_cents
            assert paid > due_cents
            assert item.suspense_cents == 0
            assert applied == due_cents
            assert applied <= called
            payable_debit, payable_credit = _net(
                conn, f"{row['investor_id']} overpayment payable", entity_id
            )
            assert payable_debit == 0
            assert payable_credit == paid - due_cents
            assert found == {("overpayment", "operations")}
            assert any(
                f"{row['investor_id']} overpayment payable" in exc["reason"]
                and "carry-forward" in exc["reason"]
                for exc in exceptions
            )
        elif case_type == "unusual_payment_method":
            assert item.outcome == "held" and item.applied_cents == 0 and applied == 0
            assert found == {("payment_method", "operations")}
        else:
            raise AssertionError(case_type)


def test_payments_not_in_the_answer_key_are_paid_in_full_and_on_time(
    conn: sqlite3.Connection,
) -> None:
    """A payment the answer key does not list is paid in full, on time.

    The answer key is read only to exclude the planted cases. Everyone else
    should clear the receivable with no exception and no days late.
    """
    results = run(conn)
    planted = {
        row["payment_entry_ref"]
        for row in csv.DictReader((DATA / "answer_key.csv").open(encoding="utf-8", newline=""))
        if row["payment_entry_ref"]
    }
    due_by_reference = {
        (row["fund_name"], row["payment_reference"]): row["due_date"]
        for row in csv.DictReader((DATA / "calls.csv").open(encoding="utf-8", newline=""))
    }
    checked = 0
    for result in results:
        for item in result.outcomes:
            if item.entry_ref in planted:
                continue
            due = due_by_reference[(result.fund_name, item.reference)]
            assert item.outcome == "paid_in_full"
            assert item.late is False
            assert item.value_date <= due
            assert item.applied_cents == item.amount_cents
            assert item.suspense_cents == 0
            assert open_exceptions(conn, payment_ref=item.entry_ref) == []
            checked += 1
    payment_count = sum(len(result.outcomes) for result in results)
    assert checked == payment_count - len(planted)
    assert checked > 0


def test_suspense_check_passes_for_both_funds_after_the_demo(conn: sqlite3.Connection) -> None:
    results = run(conn)
    as_of = date(2026, 12, 7)
    assert results
    for result in results:
        check = suspense_check(conn, result.entity_id, as_of.isoformat())
        suspense_debit, suspense_credit = _net(conn, "Cash suspense", result.entity_id)
        balance = suspense_credit - suspense_debit
        assert balance > 0
        assert check.balance_cents == balance
        assert check.total_cents == balance
        assert sum(item.amount_cents for item in check.items) == balance
        assert check.passed
        assert check.items
        for item in check.items:
            assert item.reason in {"unmatched", "held pending review"}
            assert item.owner in {"operations", "compliance", "MLRO"}
            assert item.amount_cents > 0
            assert item.currency == result.currency
            assert item.age_days == (as_of - date.fromisoformat(item.value_date)).days
            if item.reason == "unmatched":
                assert item.owner == "operations"
                assert item.investor_id is None
            else:
                assert item.investor_id
    receivable = conn.execute(
        """
        SELECT accounts.name AS name,
               SUM(journal_lines.debit) AS debits,
               SUM(journal_lines.credit) AS credits
        FROM journal_lines
        JOIN accounts ON accounts.id = journal_lines.account_id
        WHERE accounts.name LIKE '% capital call receivable'
        GROUP BY accounts.id
        """
    ).fetchall()
    assert receivable
    for row in receivable:
        assert int(row["credits"]) <= int(row["debits"])


def test_unexplained_suspense_receipt_fails_the_check(
    conn: sqlite3.Connection,
) -> None:
    entity_id = _entity(conn)
    bank = create_account(conn, "Bank", entity_id=entity_id, currency="USD")
    suspense = create_account(conn, "Cash suspense", entity_id=entity_id, currency="USD")
    post_entry(
        conn,
        entity_id=entity_id,
        entry_date="2026-04-01",
        description="Cash received NTRY-X from Pat Testpayer on 2026-04-01",
        made_by="test",
        lines=[
            JournalLine(account_id=bank, debit=5_000, credit=0),
            JournalLine(account_id=suspense, debit=0, credit=5_000),
        ],
    )
    check = suspense_check(conn, entity_id, "2026-04-11")
    assert len(check.items) == 1
    item = check.items[0]
    assert item.payment_ref == "NTRY-X"
    assert item.investor_id is None
    assert item.amount_cents == 5_000
    assert item.currency == "USD"
    assert item.value_date == "2026-04-01"
    assert item.age_days == 10
    assert item.reason == "UNEXPLAINED"
    assert item.owner is None
    assert check.total_cents == 5_000
    assert check.balance_cents == 5_000
    assert check.passed is False


def _entity(conn: sqlite3.Connection, *, threshold: str | None = None) -> int:
    entity_id = create_entity(conn, name=FUND, entity_type="fund", base_currency="USD")
    record_call_settings(conn, entity_id, fund_name=FUND)
    record_cash_settings(conn, entity_id, fund_name=FUND)
    if threshold is not None:
        record_setting(
            conn,
            entity_id=entity_id,
            setting_name=SANCTIONS_MATCH_THRESHOLD,
            value=threshold,
            effective_date="2026-01-01",
            source_document_reference="Fictional test compliance policy override",
        )
    return entity_id


def _book(
    conn: sqlite3.Connection,
    tmp_path: Path,
    *,
    investor_name: str = INVESTOR,
    payer_name: str | None = None,
    amount: str = "100.00",
    reference: str = "REF-01",
    payment_reference: str = "REF-01",
    value_date: str = DUE,
    bank_country: str = "US",
    family: str = "RCDT",
    subfamily: str = "DMCT",
    sanctions: Path | None = None,
    threshold: str | None = None,
) -> tuple[int, object]:
    entity_id = _entity(conn, threshold=threshold)
    _write_investors(tmp_path / "investors.csv", [("INV-01", investor_name, "1000.00")])
    _write_calls(
        tmp_path / "calls.csv",
        [("INV-01", investor_name, "1000.00", "100.00", payment_reference)],
    )
    _post_call(conn, tmp_path / "investors.csv")
    _write_camt(
        tmp_path / "camt.xml",
        [
            _payment(
                "NTRY-1",
                amount,
                investor_name if payer_name is None else payer_name,
                reference,
                value_date=value_date,
                bank_country=bank_country,
                family=family,
                subfamily=subfamily,
            )
        ],
    )
    result = process_statement(
        conn,
        tmp_path / "camt.xml",
        calls_path=tmp_path / "calls.csv",
        sanctions_path=sanctions,
    )
    return entity_id, result


def _assert_held(
    conn: sqlite3.Connection,
    entity_id: int,
    result: object,
    exception_type: str,
    owner: str,
) -> None:
    outcome = result.outcomes[0]
    assert outcome.outcome == "held"
    assert outcome.applied_cents == 0
    assert outcome.apply_entry_id is None
    assert _net(conn, "INV-01 capital call receivable", entity_id) == (10_000, 0)
    assert _net(conn, "Cash suspense", entity_id) == (0, 10_000)
    rows = open_exceptions(conn, payment_ref="NTRY-1")
    assert [(row["exception_type"], row["owner"]) for row in rows] == [(exception_type, owner)]


def _post_call(conn: sqlite3.Connection, investors_path: Path) -> None:
    result = run_capital_call(
        conn,
        fund_name=FUND,
        call_number=1,
        call_percent=10,
        purpose=PURPOSE,
        due_date=DUE,
        notice_date=NOTICE,
        gp_approver=GP,
        investors_path=investors_path,
    )
    assert result.status == "posted", result.detail


def _write_investors(path: Path, people: list[tuple[str, str, str]]) -> None:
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
                    "fund_name": FUND,
                    "currency": "USD",
                    "name": name,
                    "commitment": commitment,
                }
            )


def _write_calls(path: Path, rows: list[tuple[str, str, str, str, str]]) -> None:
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
        for investor_id, name, commitment, amount_due, reference in rows:
            writer.writerow(
                {
                    "call_id": "POCKET-C1",
                    "fund_name": FUND,
                    "currency": "USD",
                    "due_date": DUE,
                    "investor_id": investor_id,
                    "investor_name": name,
                    "commitment": commitment,
                    "amount_due": amount_due,
                    "payment_reference": reference,
                }
            )


def _payment(
    entry_ref: str,
    amount: str,
    payer_name: str,
    reference: str,
    *,
    value_date: str = DUE,
    bank_country: str = "US",
    family: str = "RCDT",
    subfamily: str = "DMCT",
    indicator: str = "CRDT",
) -> dict[str, str]:
    return {
        "entry_ref": entry_ref,
        "amount": amount,
        "payer_name": payer_name,
        "reference": reference,
        "value_date": value_date,
        "bank_country": bank_country,
        "family": family,
        "subfamily": subfamily,
        "indicator": indicator,
    }


def _write_camt(path: Path, payments: list[dict[str, str]]) -> Path:
    entries = []
    for payment in payments:
        entries.append(
            f"""
      <Ntry>
        <NtryRef>{payment["entry_ref"]}</NtryRef>
        <Amt Ccy="USD">{payment["amount"]}</Amt>
        <CdtDbtInd>{payment["indicator"]}</CdtDbtInd>
        <ValDt><Dt>{payment["value_date"]}</Dt></ValDt>
        <BkTxCd><Domn><Cd>PMNT</Cd><Fmly>
          <Cd>{payment["family"]}</Cd><SubFmlyCd>{payment["subfamily"]}</SubFmlyCd>
        </Fmly></Domn></BkTxCd>
        <NtryDtls><TxDtls>
          <Refs><EndToEndId>{payment["reference"]}</EndToEndId></Refs>
          <RltdPties><Dbtr><Nm>{payment["payer_name"]}</Nm>
            <PstlAdr><Ctry>US</Ctry></PstlAdr></Dbtr></RltdPties>
          <RltdAgts><DbtrAgt><FinInstnId>
            <Nm>Fictional US Test Bank</Nm>
            <PstlAdr><Ctry>{payment["bank_country"]}</Ctry></PstlAdr>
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
    return path


def _write_sanctions(path: Path, rows: list[tuple[str, str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("name", "list_name", "country", "note"))
        writer.writeheader()
        for name, country in rows:
            writer.writerow(
                {
                    "name": name,
                    "list_name": "Fictional Test Sanctions List",
                    "country": country,
                    "note": "Fictional name made up for tests.",
                }
            )
    return path


def _lines(conn: sqlite3.Connection, entry_id: int | None) -> list[tuple[str, int, int]]:
    assert entry_id is not None
    rows = conn.execute(
        """
        SELECT accounts.name AS name, journal_lines.debit AS debit, journal_lines.credit AS credit
        FROM journal_lines
        JOIN accounts ON accounts.id = journal_lines.account_id
        WHERE journal_lines.journal_entry_id = ?
        ORDER BY journal_lines.id
        """,
        (entry_id,),
    ).fetchall()
    return [(str(row["name"]), int(row["debit"]), int(row["credit"])) for row in rows]


def _net(conn: sqlite3.Connection, name: str, entity_id: int) -> tuple[int, int]:
    row = conn.execute(
        """
        SELECT COALESCE(SUM(journal_lines.debit), 0) AS debits,
               COALESCE(SUM(journal_lines.credit), 0) AS credits
        FROM journal_lines
        JOIN accounts ON accounts.id = journal_lines.account_id
        WHERE accounts.entity_id = ? AND accounts.name = ?
        """,
        (entity_id, name),
    ).fetchone()
    return int(row["debits"]), int(row["credits"])


def _assert_entries_balance(conn: sqlite3.Connection) -> None:
    rows = conn.execute(
        """
        SELECT journal_entry_id, SUM(debit) AS debits, SUM(credit) AS credits
        FROM journal_lines
        GROUP BY journal_entry_id
        """
    ).fetchall()
    assert rows
    for row in rows:
        assert int(row["debits"]) == int(row["credits"])
        assert int(row["debits"]) > 0


def _proofs(conn: sqlite3.Connection, task_id: str) -> list[sqlite3.Row]:
    return conn.execute(
        """
        SELECT agent_name, task_type, result, ai_model
        FROM proof_of_work
        WHERE task_id = ?
        ORDER BY id
        """,
        (task_id,),
    ).fetchall()


def _receipt(conn: sqlite3.Connection, entry_ref: str) -> tuple[int, str, int]:
    prefix = f"Cash received {entry_ref} from "
    rows = conn.execute(
        """
        SELECT journal_entries.id AS id, journal_entries.entry_date AS entry_date,
               accounts.name AS account_name, journal_lines.debit AS debit,
               journal_lines.credit AS credit
        FROM journal_lines
        JOIN journal_entries ON journal_entries.id = journal_lines.journal_entry_id
        JOIN accounts ON accounts.id = journal_lines.account_id
        WHERE substr(journal_entries.description, 1, ?) = ?
        """,
        (len(prefix), prefix),
    ).fetchall()
    assert rows, entry_ref
    assert len({int(row["id"]) for row in rows}) == 1
    bank = [row for row in rows if row["account_name"] == "Bank"]
    suspense = [row for row in rows if row["account_name"] == "Cash suspense"]
    assert len(bank) == 1 and len(suspense) == 1
    assert int(bank[0]["debit"]) == int(suspense[0]["credit"])
    assert int(bank[0]["credit"]) == 0
    return int(bank[0]["id"]), str(bank[0]["entry_date"]), int(bank[0]["debit"])


def _apply_cents(conn: sqlite3.Connection, entry_ref: str) -> int:
    prefix = f"Apply {entry_ref} to "
    rows = conn.execute(
        """
        SELECT accounts.name AS account_name, journal_lines.credit AS credit
        FROM journal_lines
        JOIN journal_entries ON journal_entries.id = journal_lines.journal_entry_id
        JOIN accounts ON accounts.id = journal_lines.account_id
        WHERE journal_lines.credit > 0
          AND substr(journal_entries.description, 1, ?) = ?
        """,
        (len(prefix), prefix),
    ).fetchall()
    receivable = [
        row for row in rows if str(row["account_name"]).endswith(" capital call receivable")
    ]
    assert len(receivable) <= 1
    if not receivable:
        return 0
    return int(receivable[0]["credit"])


def _called(conn: sqlite3.Connection, entity_id: int, investor_id: str, due_date: str) -> int:
    suffix = f"({investor_id}), due {due_date}"
    return _sum_side(conn, entity_id, investor_id, "Capital call ", suffix, "debit")


def _applied_to_call(conn: sqlite3.Connection, entity_id: int, investor_id: str, due_date: str) -> int:
    suffix = f"to {investor_id} capital call due {due_date}"
    return _sum_side(conn, entity_id, investor_id, "Apply ", suffix, "credit")


def _sum_side(
    conn: sqlite3.Connection,
    entity_id: int,
    investor_id: str,
    prefix: str,
    suffix: str,
    side: str,
) -> int:
    rows = conn.execute(
        f"""
        SELECT journal_entries.description AS description, journal_lines.{side} AS amount
        FROM journal_lines
        JOIN journal_entries ON journal_entries.id = journal_lines.journal_entry_id
        JOIN accounts ON accounts.id = journal_lines.account_id
        WHERE journal_entries.entity_id = ?
          AND accounts.name = ?
          AND journal_lines.{side} > 0
        """,
        (entity_id, f"{investor_id} capital call receivable"),
    ).fetchall()
    total = 0
    for row in rows:
        description = str(row["description"])
        if description.startswith(prefix) and _has_suffix(description, suffix):
            total += int(row["amount"])
    return total


def _has_suffix(description: str, suffix: str) -> bool:
    """True when description ends with suffix, or with suffix plus ', call N'."""
    if description.endswith(suffix):
        return True
    head, separator, tail = description.rpartition(", call ")
    return separator == ", call " and tail.isdigit() and head.endswith(suffix)


def _cents(text: str) -> int:
    whole, frac = text.split(".")
    return int(whole) * 100 + int(frac)
