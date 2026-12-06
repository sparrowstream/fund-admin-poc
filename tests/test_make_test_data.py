"""Prove the made-up capital-call files stay fixed and contain the planted cases."""

from __future__ import annotations

import ast
import csv
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pytest

import scripts.make_test_data as GEN
from agents.call_maker import allocate_call
from ledger.db import connect

ROOT = Path(__file__).resolve().parent.parent
NS = "urn:iso:std:iso:20022:tech:xsd:camt.053.001.02"
EXPECTED_FILES = {
    "investors.csv",
    "calls.csv",
    "answer_key.csv",
    "sanctions_list.csv",
    "camt053_USD.xml",
    "camt053_GBP.xml",
}
PLANTED_TYPES = (
    "planted_default",
    "third_party_payer",
    "high_risk_country_bank",
    "sanctions_name_match",
    "overpayment_refund_request",
    "unusual_payment_method",
    "late_one_week",
    "late_one_month",
    "short_payment",
    "wrong_reference",
)
ACTION_PHRASES = {
    "late_one_week": "late",
    "late_one_month": "chase",
    "short_payment": "shortfall",
    "wrong_reference": "manual matching",
    "planted_default": "default",
    "third_party_payer": "payer",
    "high_risk_country_bank": "compliance",
    "sanctions_name_match": "potential sanctions match",
    "overpayment_refund_request": "refund",
    "unusual_payment_method": "payment method",
}


@dataclass
class Generated:
    output_dir: Path
    db_path: Path


@dataclass
class CallRow:
    call_id: str
    fund_code: str
    fund_name: str
    currency: str
    call_number: int
    due: date
    percent: int
    investor_id: str
    investor_name: str
    commitment_minor: int
    amount_due_minor: int
    payment_reference: str
    bank_account: str


@dataclass
class Pay:
    entry_ref: str
    amount_minor: int
    currency: str
    paid_on: date
    reference: str
    debtor_name: str
    debtor_account: str
    bank_country: str
    subfamily: str
    addtl_info: str


@dataclass
class Scenario:
    investors: list[dict[str, str]]
    calls: list[CallRow]
    payments: list[Pay]
    matched: dict[tuple[str, str], Pay]
    unpaid: list[CallRow]
    answers: list[dict[str, str]]
    sanctions: list[dict[str, str]]
    output_dir: Path


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> Generated:
    output_dir = tmp_path_factory.mktemp("test-data")
    db_path = tmp_path_factory.mktemp("ledger") / "fund.db"
    GEN.generate(output_dir, db_path)
    return Generated(output_dir, db_path)


def test_running_twice_writes_identical_files(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first_db = tmp_path / "one.db"
    second_db = tmp_path / "two.db"

    GEN.generate(first, first_db)
    GEN.generate(second, second_db)
    original = _snapshot(first)

    assert original == _snapshot(second)
    assert set(original) == EXPECTED_FILES

    GEN.generate(first, first_db)
    assert _snapshot(first) == original


def test_each_fund_has_50_investors_and_two_calls(generated: Generated) -> None:
    scenario = _load_scenario(generated.output_dir)
    by_fund: dict[str, list[dict[str, str]]] = {}
    for investor in scenario.investors:
        by_fund.setdefault(investor["fund_code"], []).append(investor)

    assert len(by_fund) == 2
    assert {investor["currency"] for investor in scenario.investors} == {"USD", "GBP"}

    for fund_code, investors in by_fund.items():
        assert len(investors) == 50
        assert len({investor["currency"] for investor in investors}) == 1
        assert len({investor["fund_name"] for investor in investors}) == 1
        investor_ids = {investor["investor_id"] for investor in investors}
        commitments = {investor["investor_id"]: investor["commitment"] for investor in investors}
        fund_calls = [call for call in scenario.calls if call.fund_code == fund_code]
        call_ids = {call.call_id for call in fund_calls}
        assert len(call_ids) == 2
        for call_id in call_ids:
            rows = [call for call in fund_calls if call.call_id == call_id]
            assert len(rows) == 50
            assert {call.investor_id for call in rows} == investor_ids
            assert len({call.percent for call in rows}) == 1
            percent = rows[0].percent
            assert 0 < percent < 100
            assert len({call.due for call in rows}) == 1
            ordered = sorted(rows, key=lambda call: call.investor_id)
            call_total, amounts = allocate_call(
                [{"commitment_cents": call.commitment_minor} for call in ordered],
                percent,
            )
            assert sum(call.amount_due_minor for call in ordered) == call_total
            for call, amount in zip(ordered, amounts):
                assert call.commitment_minor == _minor(commitments[call.investor_id])
                assert call.amount_due_minor == amount
                assert call.amount_due_minor > 0


def test_exception_rates_fall_in_the_expected_ranges(generated: Generated) -> None:
    """A month-late payment is also at least a week late, so it counts in both."""
    scenario = _load_scenario(generated.output_dir)
    unpaid_investors = {call.investor_id for call in scenario.unpaid}
    unpaid_funds = {call.fund_code for call in scenario.unpaid}
    assert len(unpaid_investors) == 1
    assert len(unpaid_funds) == 1
    assert len(scenario.unpaid) == 2
    assert {call.call_id for call in scenario.unpaid} == {
        f"{scenario.unpaid[0].currency}-C1",
        f"{scenario.unpaid[0].currency}-C2",
    }

    paid_investors = {call.investor_id for call in scenario.calls} - unpaid_investors
    for investor_id in paid_investors:
        assert sum(key[1] == investor_id for key in scenario.matched) == 2

    for call_id in {call.call_id for call in scenario.calls}:
        rows = [call for call in scenario.calls if call.call_id == call_id]
        assert len(rows) == 50
        week: set[str] = set()
        month: set[str] = set()
        short: set[str] = set()
        wrong: set[str] = set()
        on_time_full = 0
        for call in rows:
            payment = scenario.matched.get((call.call_id, call.investor_id))
            if payment is None:
                continue
            days = (payment.paid_on - call.due).days
            if days >= 7:
                week.add(call.investor_id)
            if days >= 30:
                month.add(call.investor_id)
            if payment.amount_minor < call.amount_due_minor:
                short.add(call.investor_id)
            if payment.reference != call.payment_reference:
                wrong.add(call.investor_id)
            if (
                days <= 0
                and payment.amount_minor == call.amount_due_minor
                and payment.reference == call.payment_reference
            ):
                on_time_full += 1

        assert month <= week
        assert _within(len(week), 50, 3, 7)
        assert _within(len(month), 50, 1, 4)
        assert _within(len(short), 50, 5, 9)
        assert _within(len(wrong), 50, 1, 5)
        assert week.isdisjoint(short)
        assert week.isdisjoint(wrong)
        assert short.isdisjoint(wrong)
        assert on_time_full * 100 >= 70 * 50


def test_camt053_files_are_valid_xml_with_one_entry_per_payment(generated: Generated) -> None:
    scenario = _load_scenario(generated.output_dir)
    files = sorted(generated.output_dir.glob("camt053_*.xml"))
    assert [path.name for path in files] == ["camt053_GBP.xml", "camt053_USD.xml"]

    seen_currencies = set()
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert text.startswith("<?xml")
        assert "<IBAN" not in text
        root = ET.parse(path).getroot()
        assert root.tag == _q("Document")
        statements = root.findall(f".//{_q('Stmt')}")
        assert len(statements) == 1
        currency = _text(statements[0], "Acct", "Ccy")
        seen_currencies.add(currency)
        assert path.name == f"camt053_{currency}.xml"
        assert _text(statements[0], "Acct", "Id", "Othr", "Id").startswith("TEST")
        assert "Fictional" in _text(statements[0], "Acct", "Svcr", "FinInstnId", "Nm")

        entries = statements[0].findall(_q("Ntry"))
        entry_refs = set()
        total = 0
        for entry in entries:
            assert len(entry.findall(_q("NtryDtls"))) == 1
            assert len(entry.findall(f".//{_q('TxDtls')}")) == 1
            assert _text(entry, "CdtDbtInd") == "CRDT"
            assert _text(entry, "NtryRef")
            assert _desc_text(entry, "EndToEndId") == _desc_text(entry, "Ustrd")
            assert _desc_text(entry, "EndToEndId")
            amount = entry.find(_q("Amt"))
            assert amount is not None and amount.get("Ccy") == currency
            total += _minor(amount.text or "")
            entry_refs.add(_text(entry, "NtryRef"))

        opening = _balance(statements[0], "OPBD")
        closing = _balance(statements[0], "CLBD")
        assert opening == (0, currency, "CRDT")
        assert closing == (total, currency, "CRDT")

        expected_refs = {
            payment.entry_ref
            for call in scenario.calls
            if call.currency == currency
            for payment in [scenario.matched.get((call.call_id, call.investor_id))]
            if payment is not None
        }
        unpaid = [call for call in scenario.unpaid if call.currency == currency]
        obligations = [call for call in scenario.calls if call.currency == currency]
        assert entry_refs == expected_refs
        assert len(entries) == len(obligations) - len(unpaid)

    assert seen_currencies == {"USD", "GBP"}


def test_answer_key_lists_every_planted_case(generated: Generated) -> None:
    scenario = _load_scenario(generated.output_dir)
    sanction_names = {row["name"] for row in scenario.sanctions}
    investor_names = {row["name"] for row in scenario.investors}
    investor_countries = {row["country"] for row in scenario.investors} | {
        row["bank_country"] for row in scenario.investors
    }
    assert 1 <= len(scenario.sanctions) <= 20
    assert sanction_names.isdisjoint(investor_names)
    assert all("Not a real" in row["note"] for row in scenario.sanctions)

    observed: set[tuple[str, str, str]] = set()
    for call in scenario.calls:
        payment = scenario.matched.get((call.call_id, call.investor_id))
        for case_type in _cases(call, payment, sanction_names, investor_countries):
            observed.add((case_type, call.call_id, call.investor_id))

    recorded = {
        (row["case_type"], row["call_id"], row["investor_id"]) for row in scenario.answers
    }
    assert recorded == observed
    assert {row["case_type"] for row in scenario.answers} == set(PLANTED_TYPES)

    counts: dict[str, int] = {}
    for row in scenario.answers:
        counts[row["case_type"]] = counts.get(row["case_type"], 0) + 1
        phrase = ACTION_PHRASES[row["case_type"]]
        assert phrase in row["what_should_happen"].lower()
        assert row["detail"]
        call = _call_for(scenario, row["call_id"], row["investor_id"])
        assert _minor(row["amount_due"]) == call.amount_due_minor
        if row["case_type"] == "planted_default":
            assert row["payment_entry_ref"] == ""
            assert row["amount_paid"] == ""
            assert (call.call_id, call.investor_id) not in scenario.matched
            continue
        payment = scenario.matched[(call.call_id, call.investor_id)]
        assert row["payment_entry_ref"] == payment.entry_ref
        assert _minor(row["amount_paid"]) == payment.amount_minor

    for case_type in PLANTED_TYPES[:6]:
        assert counts[case_type] == (2 if case_type == "planted_default" else 1)
    default_investors = {
        row["investor_id"] for row in scenario.answers if row["case_type"] == "planted_default"
    }
    default_funds = {
        row["fund_code"] for row in scenario.answers if row["case_type"] == "planted_default"
    }
    assert len(default_investors) == 1
    assert len(default_funds) == 1

    high_risk = [
        payment
        for payment in scenario.payments
        if payment.bank_country not in investor_countries
    ]
    cheques = [payment for payment in scenario.payments if payment.subfamily == "CCHQ"]
    sanctions_hits = [payment for payment in scenario.payments if payment.debtor_name in sanction_names]
    assert len(high_risk) == 1
    assert len(cheques) == 1
    assert len(sanctions_hits) == 1
    assert _entry_ref(scenario, "high_risk_country_bank") == high_risk[0].entry_ref
    assert _entry_ref(scenario, "unusual_payment_method") == cheques[0].entry_ref
    assert _entry_ref(scenario, "sanctions_name_match") == sanctions_hits[0].entry_ref
    assert sanctions_hits[0].debtor_name in sanction_names


def test_records_are_obviously_fictional(generated: Generated) -> None:
    scenario = _load_scenario(generated.output_dir)
    for investor in scenario.investors:
        assert investor["fund_name"].startswith("Fictional")
        assert "Test" in investor["fund_name"]
        assert "test" in investor["name"].lower()
        assert investor["bank_name"].startswith("Fictional")
        assert "Test" in investor["bank_name"]
        assert investor["bank_account"].startswith("TEST")
        assert investor["bank_bic"].startswith("FAKE")
    for row in scenario.sanctions:
        assert "Testperson" in row["name"]
        assert "Fictional" in row["note"]


def test_ledger_receives_only_the_two_fund_entities(generated: Generated, tmp_path: Path) -> None:
    GEN.generate(tmp_path / "again", generated.db_path)
    scenario = _load_scenario(generated.output_dir)
    expected = {(row["fund_name"], row["currency"]) for row in scenario.investors}

    conn = connect(generated.db_path)
    try:
        entities = conn.execute(
            "SELECT name, type, base_currency, parent_entity_id FROM entities ORDER BY name"
        ).fetchall()
        assert len(entities) == 2
        assert {(row["name"], row["base_currency"]) for row in entities} == expected
        assert {row["type"] for row in entities} == {"fund"}
        assert all(row["parent_entity_id"] is None for row in entities)
        for table in ("accounts", "journal_entries", "journal_lines", "proof_of_work"):
            count = conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()["n"]
            assert count == 0
    finally:
        conn.close()


def test_generator_uses_only_the_standard_library_and_the_ledger() -> None:
    source = (ROOT / "scripts" / "make_test_data.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    assert modules <= {
        "__future__",
        "csv",
        "dataclasses",
        "datetime",
        "pathlib",
        "random",
        "sys",
        "xml",
        "ledger",
    }
    assert "Agents must not read" in source


def test_default_output_paths_are_the_project_data_folder() -> None:
    assert GEN.DEFAULT_OUTPUT_DIR == ROOT / "data" / "test"
    assert GEN.DEFAULT_DB_PATH == ROOT / "data" / "fund.db"


def _snapshot(directory: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted(directory.iterdir()) if path.is_file()}


def _load_scenario(output_dir: Path) -> Scenario:
    investors = _read_csv(output_dir / "investors.csv")
    accounts = {row["investor_id"]: row["bank_account"] for row in investors}
    calls = [_call_row(row, accounts[row["investor_id"]]) for row in _read_csv(output_dir / "calls.csv")]
    payments = _read_payments(output_dir)
    matched, unpaid = _match(calls, payments)
    return Scenario(
        investors=investors,
        calls=calls,
        payments=payments,
        matched=matched,
        unpaid=unpaid,
        answers=_read_csv(output_dir / "answer_key.csv"),
        sanctions=_read_csv(output_dir / "sanctions_list.csv"),
        output_dir=output_dir,
    )


def _call_row(row: dict[str, str], bank_account: str) -> CallRow:
    return CallRow(
        call_id=row["call_id"],
        fund_code=row["fund_code"],
        fund_name=row["fund_name"],
        currency=row["currency"],
        call_number=int(row["call_number"]),
        due=date.fromisoformat(row["due_date"]),
        percent=int(row["call_percent"]),
        investor_id=row["investor_id"],
        investor_name=row["investor_name"],
        commitment_minor=_minor(row["commitment"]),
        amount_due_minor=_minor(row["amount_due"]),
        payment_reference=row["payment_reference"],
        bank_account=bank_account,
    )


def _read_payments(output_dir: Path) -> list[Pay]:
    payments = []
    for path in sorted(output_dir.glob("camt053_*.xml")):
        root = ET.parse(path).getroot()
        for entry in root.findall(f".//{_q('Ntry')}"):
            amount = entry.find(_q("Amt"))
            if amount is None or amount.text is None:
                raise AssertionError(path)
            payments.append(
                Pay(
                    entry_ref=_text(entry, "NtryRef"),
                    amount_minor=_minor(amount.text),
                    currency=amount.get("Ccy") or "",
                    paid_on=date.fromisoformat(_text(entry, "BookgDt", "Dt")),
                    reference=_desc_text(entry, "Ustrd"),
                    debtor_name=_desc_text(entry, "Dbtr", "Nm"),
                    debtor_account=_desc_text(entry, "DbtrAcct", "Id", "Othr", "Id"),
                    bank_country=_desc_text(entry, "DbtrAgt", "FinInstnId", "PstlAdr", "Ctry"),
                    subfamily=_desc_text(entry, "SubFmlyCd"),
                    addtl_info=_text(entry, "AddtlNtryInf"),
                )
            )
    return payments


def _match(
    calls: list[CallRow], payments: list[Pay]
) -> tuple[dict[tuple[str, str], Pay], list[CallRow]]:
    by_reference = {call.payment_reference: call for call in calls}
    assert len(by_reference) == len(calls)
    matched: dict[tuple[str, str], Pay] = {}
    unmatched_payments = []
    for payment in payments:
        call = by_reference.get(payment.reference)
        if call is None:
            unmatched_payments.append(payment)
            continue
        matched[(call.call_id, call.investor_id)] = payment
    unmatched_calls = [
        call for call in calls if (call.call_id, call.investor_id) not in matched
    ]
    payments_by_account: dict[str, list[Pay]] = {}
    for payment in unmatched_payments:
        payments_by_account.setdefault(payment.debtor_account, []).append(payment)
    calls_by_account: dict[str, list[CallRow]] = {}
    for call in unmatched_calls:
        calls_by_account.setdefault(call.bank_account, []).append(call)
    unpaid = []
    for account, group in calls_by_account.items():
        found = payments_by_account.pop(account, [])
        ordered_calls = sorted(group, key=lambda call: call.call_id)
        ordered_payments = sorted(found, key=lambda payment: payment.entry_ref)
        if not ordered_payments:
            unpaid.extend(ordered_calls)
            continue
        assert len(ordered_payments) == len(ordered_calls)
        for call, payment in zip(ordered_calls, ordered_payments):
            matched[(call.call_id, call.investor_id)] = payment
    assert payments_by_account == {}
    return matched, unpaid


def _cases(
    call: CallRow,
    payment: Pay | None,
    sanction_names: set[str],
    investor_countries: set[str],
) -> set[str]:
    if payment is None:
        return {"planted_default"}
    found = set()
    days = (payment.paid_on - call.due).days
    if payment.reference != call.payment_reference:
        found.add("wrong_reference")
    elif payment.amount_minor < call.amount_due_minor:
        found.add("short_payment")
    elif days >= 30:
        found.add("late_one_month")
    elif days >= 7:
        found.add("late_one_week")
    if payment.debtor_name in sanction_names:
        found.add("sanctions_name_match")
    elif payment.debtor_name != call.investor_name:
        found.add("third_party_payer")
    if payment.bank_country not in investor_countries:
        found.add("high_risk_country_bank")
    if payment.subfamily == "CCHQ":
        found.add("unusual_payment_method")
    if payment.amount_minor > call.amount_due_minor and "refund request" in payment.addtl_info.lower():
        found.add("overpayment_refund_request")
    return found


def _call_for(scenario: Scenario, call_id: str, investor_id: str) -> CallRow:
    for call in scenario.calls:
        if call.call_id == call_id and call.investor_id == investor_id:
            return call
    raise AssertionError(f"{call_id} {investor_id}")


def _entry_ref(scenario: Scenario, case_type: str) -> str:
    refs = [row["payment_entry_ref"] for row in scenario.answers if row["case_type"] == case_type]
    assert len(refs) == 1
    return refs[0]


def _balance(statement: ET.Element, code: str) -> tuple[int, str, str]:
    for bal in statement.findall(_q("Bal")):
        if _text(bal, "Tp", "CdOrPrtry", "Cd") != code:
            continue
        amount = bal.find(_q("Amt"))
        if amount is None or amount.text is None:
            raise AssertionError(code)
        return _minor(amount.text), amount.get("Ccy") or "", _text(bal, "CdtDbtInd")
    raise AssertionError(code)


def _desc_text(entry: ET.Element, *tags: str) -> str:
    node = entry.find(f".//{_q(tags[0])}")
    for tag in tags[1:]:
        if node is None:
            return ""
        node = node.find(_q(tag))
    if node is None or node.text is None:
        return ""
    return node.text.strip()


def _text(parent: ET.Element, *tags: str) -> str:
    node: ET.Element | None = parent
    for tag in tags:
        if node is None:
            return ""
        node = node.find(_q(tag))
    if node is None or node.text is None:
        return ""
    return node.text.strip()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _minor(text: str) -> int:
    whole, frac = text.split(".")
    assert whole.isdecimal() and frac.isdecimal() and len(frac) == 2
    return int(whole) * 100 + int(frac)


def _within(count: int, total: int, low_percent: int, high_percent: int) -> bool:
    return low_percent * total <= count * 100 <= high_percent * total


def _q(name: str) -> str:
    return f"{{{NS}}}{name}"
