"""Prove investor notices are filled from the books and released only when they check out.

These tests never call Gemini. A fake writer supplies the wording, except the
fallback tests, which use the real writer with no key or a failed request.
"""

from __future__ import annotations

import ast
import csv
import sqlite3
from pathlib import Path

import pytest

from agents.call_types import CallProposal, CapitalCallResult, CheckReport, InvestorAmount
from agents.capital_call import run_capital_call
from agents.notice_checker import check_notices
from agents.notice_types import NoticeWording
from agents.notice_writer import FALLBACK_TEMPLATE, build_prompt, write_wording
from agents.notices import issue_notices
from ledger import (
    JournalLine,
    connect,
    create_account,
    create_entity,
    post_entry,
)
from ledger.settings import record_call_settings, record_receiving_account

ROOT = Path(__file__).resolve().parent.parent
USD_FUND = "Fictional Larkspur Test Fund I"
POCKET = "Fictional Pocket Test Fund"
NOTICE = "2026-03-02"
DUE = "2026-03-16"
SHORT_NOTICE = "2026-03-12"
PURPOSE = "Fictional portfolio investment"
GP = "Greer Testpartner"
USD_BANK = (
    "Fictional Custodian Test Bank, account TEST-COLLECTION-USD, BIC FAKEUSXX, USD"
)
POCKET_BANK = (
    "Fictional Custodian Test Bank, account TEST-COLLECTION-POCKET, "
    "BIC FAKEUSXX, USD"
)

CLEAN = (
    "Dear {investor_name},\n\n"
    "Please pay {currency} {amount} by {due_date}. "
    "Quote payment reference {payment_reference}. "
    "Bank details: {bank_details}.\n"
)
NUMBERED = (
    "Dear {investor_name},\n\n"
    "This call is number 2. "
    "Please pay {currency} {amount} by {due_date}. "
    "Quote payment reference {payment_reference}. "
    "Bank details: {bank_details}.\n"
)


@pytest.fixture
def conn(tmp_path: Path):
    connection = connect(tmp_path / "fund.db")
    yield connection
    connection.close()


def test_placeholders_are_filled_with_exact_figures(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    entity_id = _fund(conn, USD_FUND)
    seen: list[tuple[str, str]] = []

    def fake_writer(fund_name: str, purpose: str) -> NoticeWording:
        seen.append((fund_name, purpose))
        return NoticeWording(CLEAN, "fake-notice-model")

    call = run_capital_call(
        conn,
        fund_name=USD_FUND,
        call_number=1,
        call_percent=20,
        purpose=PURPOSE,
        due_date=DUE,
        notice_date=NOTICE,
        gp_approver=GP,
    )
    assert call.status == "posted"
    output = tmp_path / "notices"
    result = issue_notices(conn, call, writer=fake_writer, output_dir=output)

    assert result.status == "released"
    assert result.model == "fake-notice-model"
    assert seen == [(USD_FUND, PURPOSE)]
    assert not any(character.isdigit() for character in PURPOSE)
    debit = conn.execute(
        """
        SELECT journal_lines.debit AS debit
        FROM journal_lines
        JOIN accounts ON accounts.id = journal_lines.account_id
        WHERE accounts.entity_id = ? AND accounts.name = ?
          AND journal_lines.debit > 0
        """,
        (entity_id, "USD-01 capital call receivable"),
    ).fetchone()
    assert int(debit["debit"]) == 60_000_000

    investors = _by_id(ROOT / "data" / "test" / "investors.csv", USD_FUND)
    calls = [
        row
        for row in _rows(ROOT / "data" / "test" / "calls.csv")
        if row["fund_name"] == USD_FUND and row["due_date"] == DUE
    ]
    assert len(calls) == 50
    assert len(list(output.rglob("*.txt"))) == 50
    for row in calls:
        investor = investors[row["investor_id"]]
        letter = (output / row["call_id"] / f"{row['investor_id']}.txt").read_text(
            encoding="utf-8"
        )
        expected = _headed(
            CLEAN,
            investor_name=investor["name"],
            amount=_grouped(row["amount_due"]),
            currency=row["currency"],
            due_date=row["due_date"],
            notice_date=NOTICE,
            call_number=row["call_number"],
            payment_reference=row["payment_reference"],
            bank_details=USD_BANK,
        )
        assert letter == expected
        assert "{" not in letter
        assert investor["bank_account"] not in letter

    avery = (output / "USD-C1" / "USD-01.txt").read_text(encoding="utf-8")
    assert avery.startswith("Notice date: 2026-03-02\nCall number: 1\n")
    assert "Avery Quilltest" in avery
    assert "USD 600,000.00" in avery
    assert "2026-03-16" in avery
    assert "USD-C1-01" in avery
    assert "TEST-COLLECTION-USD" in avery
    assert "TESTUSD0001" not in avery
    assert "USD-C1-02" not in avery

    proofs = _notice_proofs(conn, call.task_id)
    assert [(row["task_type"], row["result"]) for row in proofs] == [
        ("notice_writer", "drafted"),
        ("notice_fill", "filled"),
        ("notice_checker", "agree"),
        ("notice_release", "released"),
    ]
    assert {row["ai_model"] for row in proofs} == {"fake-notice-model"}


def test_wording_with_a_number_is_rejected(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    _fund(conn, POCKET)
    investors = _write_investors(tmp_path, [("INV-01", "Avery Quilltest", "1000.00", "0001")])
    calls = _write_calls(
        tmp_path,
        [("INV-01", "Avery Quilltest", "1000.00", "100.00", "PKT-C1-01")],
    )
    call = _posted_call(conn, investors)
    output = tmp_path / "notices"

    def numbered(fund_name: str, purpose: str) -> NoticeWording:
        return NoticeWording(NUMBERED, "fake-notice-model")

    result = issue_notices(
        conn,
        call,
        writer=numbered,
        output_dir=output,
        investors_path=investors,
        calls_path=calls,
    )
    assert result.status == "exception"
    assert result.check is not None and result.check.agrees is False
    assert "bank details: 2." in result.detail
    assert list(output.rglob("*.txt")) == []
    proofs = _notice_proofs(conn, call.task_id)
    assert "released" not in [row["result"] for row in proofs]
    assert proofs[-1]["result"] == "exception"


def test_fallback_works_with_no_key(
    conn: sqlite3.Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fund(conn, POCKET)
    investors = _write_investors(tmp_path, [("INV-01", "Avery Quilltest", "1000.00", "0001")])
    calls = _write_calls(
        tmp_path,
        [("INV-01", "Avery Quilltest", "1000.00", "100.00", "PKT-C1-01")],
    )
    call = _posted_call(conn, investors)
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setattr("agents.notice_writer.load_dotenv", lambda *args, **kwargs: False)
    requested: list[str] = []

    def explode(api_key: str, model: str, fund_name: str, purpose: str) -> str:
        requested.append(model)
        raise AssertionError("Gemini must not be called when there is no key.")

    monkeypatch.setattr("agents.notice_writer._request_wording", explode)
    wording = write_wording(POCKET, PURPOSE)
    assert wording.model == "none"
    assert wording.template == FALLBACK_TEMPLATE
    assert not any(character.isdigit() for character in wording.template)

    output = tmp_path / "notices"
    result = issue_notices(
        conn,
        call,
        output_dir=output,
        investors_path=investors,
        calls_path=calls,
    )
    assert requested == []
    assert result.status == "released"
    assert result.model == "none"
    letter = (output / "PKT-C1" / "INV-01.txt").read_text(encoding="utf-8")
    assert letter == _headed(
        FALLBACK_TEMPLATE,
        investor_name="Avery Quilltest",
        amount="100.00",
        currency="USD",
        due_date=DUE,
        notice_date=NOTICE,
        call_number="1",
        payment_reference="PKT-C1-01",
        bank_details=POCKET_BANK,
    )
    assert "TESTPOCKET0001" not in letter
    assert {row["ai_model"] for row in _notice_proofs(conn, call.task_id)} == {"none"}


def test_fallback_releases_every_notice_for_a_posted_call(
    conn: sqlite3.Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real filler and the real checker, with the fixed template and no Gemini call."""
    _fund(conn, POCKET)
    investors = _write_investors(
        tmp_path,
        [
            ("INV-01", "Avery Quilltest", "1000.00", "0001"),
            ("INV-02", "Blake Quilltest", "2000.00", "0002"),
        ],
    )
    calls = _write_calls(
        tmp_path,
        [
            ("INV-01", "Avery Quilltest", "1000.00", "100.00", "PKT-C1-01"),
            ("INV-02", "Blake Quilltest", "2000.00", "200.00", "PKT-C1-02"),
        ],
    )
    call = _posted_call(conn, investors)
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setattr("agents.notice_writer.load_dotenv", lambda *args, **kwargs: False)

    def explode(api_key: str, model: str, fund_name: str, purpose: str) -> str:
        raise AssertionError("Gemini must not be called.")

    monkeypatch.setattr("agents.notice_writer._request_wording", explode)
    output = tmp_path / "notices"
    result = issue_notices(
        conn,
        call,
        output_dir=output,
        investors_path=investors,
        calls_path=calls,
    )
    assert result.status == "released"
    assert result.model == "none"
    assert result.check is not None and result.check.agrees
    letters = sorted(output.rglob("*.txt"))
    assert [path.name for path in letters] == ["INV-01.txt", "INV-02.txt"]
    assert "100.00" in letters[0].read_text(encoding="utf-8")
    assert "200.00" in letters[1].read_text(encoding="utf-8")


def test_repeated_due_date_and_reference_are_allowed(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    """The same due date and payment reference may appear more than once."""
    _fund(conn, POCKET)
    investors = _write_investors(tmp_path, [("INV-01", "Avery Quilltest", "1000.00", "0001")])
    calls = _write_calls(
        tmp_path,
        [("INV-01", "Avery Quilltest", "1000.00", "100.00", "PKT-C1-01")],
    )
    call = _posted_call(conn, investors)
    repeated = (
        "Dear {investor_name},\n\n"
        "Please pay {currency} {amount} by {due_date}. "
        "Quote payment reference {payment_reference}. "
        "Bank details: {bank_details}.\n"
        "Pay on or before {due_date} and quote {payment_reference} again.\n"
    )
    output = tmp_path / "notices"
    result = issue_notices(
        conn,
        call,
        writer=lambda fund_name, purpose: NoticeWording(repeated, "fake-notice-model"),
        output_dir=output,
        investors_path=investors,
        calls_path=calls,
    )
    assert result.status == "released"
    letter = (output / "PKT-C1" / "INV-01.txt").read_text(encoding="utf-8")
    assert letter.count("2026-03-16") == 2
    assert letter.count("PKT-C1-01") == 2


def test_gemini_failure_uses_the_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.setattr("agents.notice_writer.load_dotenv", lambda *args, **kwargs: False)

    def explode(api_key: str, model: str, fund_name: str, purpose: str) -> str:
        raise RuntimeError("Gemini did not respond.")

    monkeypatch.setattr("agents.notice_writer._request_wording", explode)
    wording = write_wording(POCKET, PURPOSE)
    assert wording.model == "none"
    assert wording.template == FALLBACK_TEMPLATE


def test_nothing_is_released_when_a_check_fails(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    _fund(conn, POCKET)
    investors = _write_investors(
        tmp_path,
        [
            ("INV-01", "Avery Quilltest", "1000.00", "0001"),
            ("INV-02", "Blake Quilltest", "2000.00", "0002"),
        ],
    )
    calls = _write_calls(
        tmp_path,
        [
            ("INV-01", "Avery Quilltest", "1000.00", "100.00", "PKT-C1-01"),
            ("INV-02", "Blake Quilltest", "2000.00", "1.00", "PKT-C1-02"),
        ],
    )
    call = _posted_call(conn, investors, percent=10)
    output = tmp_path / "notices"
    result = issue_notices(
        conn,
        call,
        writer=lambda fund_name, purpose: NoticeWording(CLEAN, "fake-notice-model"),
        output_dir=output,
        investors_path=investors,
        calls_path=calls,
    )
    assert result.status == "exception"
    assert "INV-02" in result.detail
    assert "does not match" in result.detail
    assert list(output.rglob("*.txt")) == []
    assert not output.exists()
    released = [
        row["result"] for row in _notice_proofs(conn, call.task_id) if row["result"] == "released"
    ]
    assert released == []


def test_short_notice_releases_nothing(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    entity_id = _fund(conn, POCKET)
    investors = _write_investors(
        tmp_path,
        [
            ("INV-01", "Avery Quilltest", "1000.00", "0001"),
            ("INV-02", "Blake Quilltest", "2000.00", "0002"),
        ],
    )
    calls = _write_calls(
        tmp_path,
        [
            ("INV-01", "Avery Quilltest", "1000.00", "100.00", "PKT-C1-01"),
            ("INV-02", "Blake Quilltest", "2000.00", "200.00", "PKT-C1-02"),
        ],
        due=DUE,
    )
    first = _manual_post(conn, entity_id, "INV-01", "Avery Quilltest", 10_000, SHORT_NOTICE)
    second = _manual_post(conn, entity_id, "INV-02", "Blake Quilltest", 20_000, SHORT_NOTICE)
    call = _result(entity_id, investors, (first, second), SHORT_NOTICE, 30_000)
    output = tmp_path / "notices"
    result = issue_notices(
        conn,
        call,
        writer=lambda fund_name, purpose: NoticeWording(CLEAN, "fake-notice-model"),
        output_dir=output,
        investors_path=investors,
        calls_path=calls,
    )
    assert result.status == "exception"
    assert "10" in result.detail
    assert "business days" in result.detail
    assert list(output.rglob("*.txt")) == []


def test_notice_pays_the_fund_not_the_investor(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    entity_id = _fund(conn, POCKET)
    investors = _write_investors(tmp_path, [("INV-01", "Avery Quilltest", "1000.00", "0001")])
    calls = _write_calls(
        tmp_path,
        [("INV-01", "Avery Quilltest", "1000.00", "100.00", "PKT-C1-01")],
    )
    call = _posted_call(conn, investors)
    output = tmp_path / "notices"
    result = issue_notices(
        conn,
        call,
        writer=lambda fund_name, purpose: NoticeWording(CLEAN, "fake-notice-model"),
        output_dir=output,
        investors_path=investors,
        calls_path=calls,
    )
    assert result.status == "released"
    letter = (output / "PKT-C1" / "INV-01.txt").read_text(encoding="utf-8")
    assert "TEST-COLLECTION-POCKET" in letter
    assert "TESTPOCKET0001" not in letter
    tampered = {"INV-01": letter + " TESTPOCKET0001"}
    report = check_notices(
        conn,
        entity_id=entity_id,
        entry_ids=call.entry_ids,
        template=CLEAN,
        bodies=tampered,
        investors_path=investors,
        calls_path=calls,
    )
    assert report.agrees is False
    assert any("TESTPOCKET0001" in reason for reason in report.reasons)


def test_notice_date_and_call_number_are_at_the_top(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    _fund(conn, POCKET)
    investors = _write_investors(tmp_path, [("INV-01", "Avery Quilltest", "1000.00", "0001")])
    calls = _write_calls(
        tmp_path,
        [("INV-01", "Avery Quilltest", "1000.00", "100.00", "PKT-C1-01")],
    )
    call = _posted_call(conn, investors)
    output = tmp_path / "notices"
    result = issue_notices(
        conn,
        call,
        writer=lambda fund_name, purpose: NoticeWording(CLEAN, "fake-notice-model"),
        output_dir=output,
        investors_path=investors,
        calls_path=calls,
    )
    assert result.status == "released"
    letter = (output / "PKT-C1" / "INV-01.txt").read_text(encoding="utf-8")
    assert letter.startswith("Notice date: 2026-03-02\nCall number: 1\n\n")


def test_amounts_use_thousands_separators(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    _fund(conn, POCKET)
    investors = _write_investors(tmp_path, [("INV-01", "Avery Quilltest", "10000.00", "0001")])
    calls = _write_calls(
        tmp_path,
        [("INV-01", "Avery Quilltest", "10000.00", "1000.00", "PKT-C1-01")],
    )
    call = _posted_call(conn, investors)
    output = tmp_path / "notices"
    result = issue_notices(
        conn,
        call,
        writer=lambda fund_name, purpose: NoticeWording(CLEAN, "fake-notice-model"),
        output_dir=output,
        investors_path=investors,
        calls_path=calls,
    )
    assert result.status == "released"
    letter = (output / "PKT-C1" / "INV-01.txt").read_text(encoding="utf-8")
    assert "USD 1,000.00" in letter
    assert "1000.00" not in letter


def test_long_dash_is_saved_as_a_plain_hyphen(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    _fund(conn, POCKET)
    investors = _write_investors(tmp_path, [("INV-01", "Avery Quilltest", "1000.00", "0001")])
    calls = _write_calls(
        tmp_path,
        [("INV-01", "Avery Quilltest", "1000.00", "100.00", "PKT-C1-01")],
    )
    call = _posted_call(conn, investors)
    dashed = (
        "Dear {investor_name},\n\n"
        "This is a capital call \u2013 please pay {currency} {amount} by {due_date}. "
        "Quote {payment_reference}. Bank: {bank_details}.\n"
    )
    output = tmp_path / "notices"
    result = issue_notices(
        conn,
        call,
        writer=lambda fund_name, purpose: NoticeWording(dashed, "fake-notice-model"),
        output_dir=output,
        investors_path=investors,
        calls_path=calls,
    )
    assert result.status == "released"
    path = output / "PKT-C1" / "INV-01.txt"
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    assert "\u2013" not in text
    assert "capital call - please pay" in text
    assert all(character == "\n" or 32 <= ord(character) <= 126 for character in text)


def test_prompt_sends_only_the_fund_name_and_purpose() -> None:
    prompt = build_prompt(USD_FUND, PURPOSE)
    assert USD_FUND in prompt
    assert PURPOSE in prompt
    assert "{amount}" in prompt
    assert "{payment_reference}" in prompt
    assert not any(character.isdigit() for character in prompt)
    assert "600000" not in prompt
    assert "2026" not in prompt


def test_checker_does_not_use_the_writer() -> None:
    source = (ROOT / "agents" / "notice_checker.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module not in {"agents.notice_writer", "agents.notices", "agents.call_maker"}
        elif isinstance(node, ast.Import):
            assert all(
                "notice_writer" not in alias.name and "call_maker" not in alias.name
                for alias in node.names
            )
    assert "answer_key.csv" in source


def test_notice_agents_refuse_the_answer_key(
    conn: sqlite3.Connection, tmp_path: Path
) -> None:
    blocked = tmp_path / "answer_key.csv"
    blocked.write_text("investor_id\n", encoding="utf-8")
    investors = _write_investors(tmp_path, [("INV-01", "Avery Quilltest", "1000.00", "0001")])
    call = _result(1, investors, (), NOTICE, 0)
    call = CapitalCallResult(
        status="refused",
        task_id="blocked",
        proposal=call.proposal,
        check=None,
        entry_ids=(),
        proof_ids=(),
        detail="refused",
    )
    with pytest.raises(RuntimeError, match="answer key"):
        issue_notices(conn, call, calls_path=blocked, investors_path=investors)
    with pytest.raises(RuntimeError, match="answer key"):
        check_notices(
            conn,
            entity_id=1,
            entry_ids=(),
            template=CLEAN,
            bodies={},
            investors_path=blocked,
            calls_path=investors,
        )


def _posted_call(
    conn: sqlite3.Connection, investors: Path, *, percent: int = 10
) -> CapitalCallResult:
    call = run_capital_call(
        conn,
        fund_name=POCKET,
        call_number=1,
        call_percent=percent,
        purpose=PURPOSE,
        due_date=DUE,
        notice_date=NOTICE,
        gp_approver=GP,
        investors_path=investors,
    )
    assert call.status == "posted"
    return call


def _fund(conn: sqlite3.Connection, name: str) -> int:
    entity_id = create_entity(conn, name=name, entity_type="fund", base_currency="USD")
    record_call_settings(conn, entity_id, fund_name=name)
    account = "TEST-COLLECTION-USD" if name == USD_FUND else "TEST-COLLECTION-POCKET"
    record_receiving_account(
        conn,
        entity_id,
        fund_name=name,
        bank_name="Fictional Custodian Test Bank",
        account_number=account,
        bic="FAKEUSXX",
        currency="USD",
    )
    return entity_id


def _write_investors(
    tmp_path: Path, people: list[tuple[str, str, str, str]]
) -> Path:
    path = tmp_path / "investors.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "investor_id",
                "fund_name",
                "currency",
                "name",
                "commitment",
                "bank_account",
                "bank_name",
                "bank_bic",
                "bank_country",
            ),
        )
        writer.writeheader()
        for investor_id, name, commitment, account_tail in people:
            writer.writerow(
                {
                    "investor_id": investor_id,
                    "fund_name": POCKET,
                    "currency": "USD",
                    "name": name,
                    "commitment": commitment,
                    "bank_account": f"TESTPOCKET{account_tail}",
                    "bank_name": "Fictional Test Bank",
                    "bank_bic": "FAKEUSXX",
                    "bank_country": "US",
                }
            )
    return path


def _write_calls(
    tmp_path: Path,
    people: list[tuple[str, str, str, str, str]],
    *,
    due: str = DUE,
) -> Path:
    path = tmp_path / "calls.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "call_id",
                "call_number",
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
        for investor_id, name, commitment, amount_due, reference in people:
            writer.writerow(
                {
                    "call_id": "PKT-C1",
                    "call_number": "1",
                    "fund_name": POCKET,
                    "currency": "USD",
                    "due_date": due,
                    "investor_id": investor_id,
                    "investor_name": name,
                    "commitment": commitment,
                    "amount_due": amount_due,
                    "payment_reference": reference,
                }
            )
    return path


def _manual_post(
    conn: sqlite3.Connection,
    entity_id: int,
    investor_id: str,
    investor_name: str,
    cents: int,
    notice_date: str,
) -> int:
    receivable = create_account(
        conn,
        f"{investor_id} capital call receivable",
        entity_id=entity_id,
        currency="USD",
    )
    called = create_account(
        conn,
        f"{investor_id} called capital",
        entity_id=entity_id,
        currency="USD",
    )
    return post_entry(
        conn,
        entity_id=entity_id,
        entry_date=notice_date,
        description=(
            f"Capital call {PURPOSE} for {investor_name} "
            f"({investor_id}), due {DUE}"
        ),
        made_by="capital-call-workflow",
        lines=[
            JournalLine(account_id=receivable, debit=cents, credit=0),
            JournalLine(account_id=called, debit=0, credit=cents),
        ],
    )


def _result(
    entity_id: int,
    investors: Path,
    entry_ids: tuple[int, ...],
    notice_date: str,
    total_cents: int,
) -> CapitalCallResult:
    proposal = CallProposal(
        fund_name=POCKET,
        entity_id=entity_id,
        currency="USD",
        call_percent=10,
        purpose=PURPOSE,
        notice_date=notice_date,
        due_date=DUE,
        call_total_cents=total_cents,
        investors_path=str(investors),
        lines=(
            InvestorAmount("INV-01", "Avery Quilltest", 100_000, 10_000),
        ),
        accepted=True,
        reasons=(),
    )
    return CapitalCallResult(
        status="posted",
        task_id="manual-call",
        proposal=proposal,
        check=CheckReport(True, ()),
        entry_ids=entry_ids,
        proof_ids=(),
        detail="posted",
    )


def _fill(template: str, **values: str) -> str:
    text = template
    for name, value in values.items():
        text = text.replace("{" + name + "}", value)
    return text


def _headed(template: str, **values: str) -> str:
    body = _fill(template, **values)
    return (
        f"Notice date: {values['notice_date']}\n"
        f"Call number: {values['call_number']}\n\n"
        f"{body}"
    )


def _grouped(amount: str) -> str:
    whole, frac = amount.split(".")
    return f"{int(whole):,}.{frac}"


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _by_id(path: Path, fund_name: str) -> dict[str, dict[str, str]]:
    return {
        row["investor_id"]: row
        for row in _rows(path)
        if row["fund_name"] == fund_name
    }


def _notice_proofs(conn: sqlite3.Connection, task_id: str) -> list[sqlite3.Row]:
    return conn.execute(
        """
        SELECT task_type, result, ai_model
        FROM proof_of_work
        WHERE task_id = ? AND task_type LIKE 'notice%'
        ORDER BY id
        """,
        (task_id,),
    ).fetchall()
