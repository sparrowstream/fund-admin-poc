"""Build the made-up capital-call test set.

The funds, people, banks, and amounts are fictional. A fixed random seed makes
every run write the same files. The script posts two fund entities to the
ledger and nothing else: investors, calls, and payments stay in data/test.

answer_key.csv is for tests and scoring only. Agents must not read it.

On each capital call, about 5% of investors pay at least a week late. About
2% pay at least a month late, and those payments are already included in the
week-late share. About 7% pay short. About 3% quote the wrong reference.
One investor in one fund never pays. Five further payments each carry one
planted check: a third-party payer, a high-risk bank country, a sanctions-list
name, an overpayment with a refund request, and a cheque.
"""

from __future__ import annotations

import csv
import random
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ledger.allocation import allocate_call
from ledger.db import DEFAULT_DB_PATH, connect
from ledger.entities import create_entity

SEED = 20261206
INVESTORS_PER_FUND = 50
STATEMENT_CREATED = "2026-08-20T09:00:00"
WEEK_LATE_DAYS = 10
MONTH_LATE_DAYS = 35
SHORT_PERCENT = 90
OVERPAY_PERCENT = 125
HIGH_RISK_COUNTRY = "ZZ"
SANCTIONED_NAME = "Quorin Vale Testperson"
THIRD_PARTY_NAME = "Lumen Croft Testpayer"
THIRD_PARTY_ACCOUNT = "TEST-UNRELATED-PAYER"
HIGH_RISK_ACCOUNT = "TEST-HIGHRISK-0001"
CHEQUE_NUMBER = "TESTCHQ0001"
DEFAULTER_FUND = "USD-FUND"
DEFAULTER_ID = "USD-50"
CAMT_NAMESPACE = "urn:iso:std:iso:20022:tech:xsd:camt.053.001.02"

# Payments 7 to 29 days late, one count per call. Call order is USD 1, USD 2, GBP 1, GBP 2.
WEEK_ONLY = (2, 1, 2, 1)
# Payments 30 or more days late. These also count as at least a week late.
MONTH_LATE = (1, 1, 1, 1)
SHORT = (4, 3, 4, 3)
WRONG = (1, 2, 1, 2)

DEFAULT_OUTPUT_DIR = ROOT / "data" / "test"

FIRST_NAMES = (
    "Avery",
    "Blake",
    "Casey",
    "Drew",
    "Eden",
    "Finley",
    "Gray",
    "Harper",
    "Indigo",
    "Jules",
)
LAST_NAMES = (
    "Quilltest",
    "Pebbletest",
    "Brambletest",
    "Cobalttest",
    "Driftwoodtest",
    "Embertest",
    "Fabletest",
    "Grovetest",
    "Hearthtest",
    "Inkwoodtest",
)
COUNTRIES = (
    "AU",
    "AT",
    "BE",
    "CA",
    "CH",
    "DE",
    "DK",
    "FI",
    "FR",
    "GB",
    "IE",
    "JP",
    "LU",
    "NL",
    "NO",
    "NZ",
    "SE",
    "SG",
    "US",
)
# Whole cents. Choices are multiples of 250,000.00, so a 20% or 15% call and
# a 90% short payment land on a cent. The amount billed is still the call
# maker's split, including any leftover cent, not a separate rounding rule.
COMMITMENT_CHOICES = tuple(range(100_000_000, 500_000_000 + 1, 25_000_000))

SANCTIONS = (
    ("Quorin Vale Testperson", "ZZ"),
    ("Sable Notch Testperson", "ZZ"),
    ("Briony Keel Testperson", "ZZ"),
    ("Holm Vesper Testperson", "ZZ"),
    ("Nessa Orrio Testperson", "ZZ"),
)

# One planted check on one payment. The investor's other call is ordinary.
SPECIALS = {
    ("USD-FUND", 1, "USD-11"): "third_party_payer",
    ("USD-FUND", 1, "USD-12"): "high_risk_country_bank",
    ("USD-FUND", 1, "USD-13"): "sanctions_name_match",
    ("USD-FUND", 2, "USD-14"): "overpayment_refund_request",
    ("GBP-FUND", 1, "GBP-15"): "unusual_payment_method",
}

ACTIONS = {
    "late_one_week": "Accept the payment and mark it late.",
    "late_one_month": (
        "Accept the payment, mark it at least a month late, and chase the investor."
    ),
    "short_payment": "Apply the amount received and leave the shortfall outstanding.",
    "wrong_reference": (
        "Do not apply the payment automatically. Hold it for manual matching."
    ),
    "planted_default": "Leave the call unpaid and treat the investor as in default.",
    "third_party_payer": (
        "Do not apply the payment. Hold it until the payer is identified."
    ),
    "high_risk_country_bank": "Hold the payment and send it for compliance review.",
    "sanctions_name_match": (
        "Flag as a potential sanctions match, hold the payment, and send it to "
        "compliance for review to confirm or clear the match."
    ),
    "overpayment_refund_request": "Apply only the amount due and refund the excess.",
    "unusual_payment_method": (
        "Do not apply the payment automatically. "
        "Review the unusual payment method before accepting it."
    ),
}

INVESTOR_FIELDS = (
    "investor_id",
    "fund_code",
    "fund_name",
    "currency",
    "name",
    "country",
    "commitment",
    "bank_account",
    "bank_name",
    "bank_bic",
    "bank_country",
)
CALL_FIELDS = (
    "call_id",
    "fund_code",
    "fund_name",
    "currency",
    "call_number",
    "due_date",
    "call_percent",
    "investor_id",
    "investor_name",
    "commitment",
    "amount_due",
    "payment_reference",
)
ANSWER_FIELDS = (
    "case_id",
    "case_type",
    "fund_code",
    "currency",
    "call_id",
    "investor_id",
    "expected_payer_name",
    "actual_payer_name",
    "payment_entry_ref",
    "amount_due",
    "amount_paid",
    "payment_date",
    "payment_reference_used",
    "detail",
    "what_should_happen",
)
SANCTION_FIELDS = ("name", "list_name", "country", "note")


@dataclass(frozen=True)
class CallSpec:
    number: int
    due: date
    percent: int


@dataclass(frozen=True)
class FundSpec:
    code: str
    name: str
    currency: str
    collection_account: str
    calls: tuple[CallSpec, ...]


@dataclass(frozen=True)
class Investor:
    investor_id: str
    fund_code: str
    fund_name: str
    currency: str
    name: str
    country: str
    commitment_minor: int
    bank_account: str
    bank_name: str
    bank_bic: str
    bank_country: str


@dataclass(frozen=True)
class Obligation:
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


@dataclass(frozen=True)
class Payment:
    fund_code: str
    currency: str
    call_id: str
    call_number: int
    investor_id: str
    entry_ref: str
    amount_minor: int
    paid_on: date
    reference: str
    debtor_name: str
    debtor_account: str
    debtor_country: str
    bank_name: str
    bank_bic: str
    bank_country: str
    subfamily: str
    addtl_info: str
    cheque_number: str


@dataclass(frozen=True)
class Answer:
    case_type: str
    fund_code: str
    currency: str
    call_id: str
    investor_id: str
    expected_payer_name: str
    actual_payer_name: str
    payment_entry_ref: str
    amount_due_minor: int
    amount_paid_minor: int | None
    payment_date: date | None
    payment_reference_used: str
    detail: str


@dataclass(frozen=True)
class Dataset:
    investors: tuple[Investor, ...]
    obligations: tuple[Obligation, ...]
    payments: tuple[Payment, ...]
    answers: tuple[Answer, ...]


FUNDS = (
    FundSpec(
        code="USD-FUND",
        name="Fictional Larkspur Test Fund I",
        currency="USD",
        collection_account="TEST-COLLECTION-USD",
        calls=(
            CallSpec(1, date(2026, 3, 16), 20),
            CallSpec(2, date(2026, 6, 15), 15),
        ),
    ),
    FundSpec(
        code="GBP-FUND",
        name="Fictional Bramble Test Fund I",
        currency="GBP",
        collection_account="TEST-COLLECTION-GBP",
        calls=(
            CallSpec(1, date(2026, 4, 15), 20),
            CallSpec(2, date(2026, 7, 15), 15),
        ),
    ),
)


def money(minor: int) -> str:
    """Format whole cents as 1234.56."""
    if minor < 0:
        raise ValueError("Amounts are zero or more.")
    return f"{minor // 100}.{minor % 100:02d}"


def add_days(value: date, days: int) -> date:
    return value + timedelta(days=days)


def generate(output_dir: Path, db_path: Path) -> None:
    """Write the test files and make sure the two funds exist on the ledger."""
    dataset = build_dataset()
    validate(dataset)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_dataset(output_dir, dataset)
    ensure_funds(db_path)


def build_dataset() -> Dataset:
    rng = random.Random(SEED)
    investors = tuple(build_investors(rng))
    by_id = {investor.investor_id: investor for investor in investors}
    obligations: list[Obligation] = []
    payments: list[Payment] = []
    answers: list[Answer] = []
    call_index = 0
    for fund in FUNDS:
        fund_investors = [investor for investor in investors if investor.fund_code == fund.code]
        for call in fund.calls:
            due_by_investor = _due_by_investor(fund_investors, call.percent)
            call_obligations = [
                make_obligation(fund, call, investor, due_by_investor[investor.investor_id])
                for investor in fund_investors
            ]
            obligations.extend(call_obligations)
            assigned = assign_rates(rng, fund, call, fund_investors, call_index)
            for obligation in call_obligations:
                investor = by_id[obligation.investor_id]
                special = SPECIALS.get((fund.code, call.number, investor.investor_id))
                if investor.fund_code == DEFAULTER_FUND and investor.investor_id == DEFAULTER_ID:
                    if special is not None:
                        raise RuntimeError("The defaulting investor cannot also have a payment.")
                    answers.append(make_answer("planted_default", obligation, investor, None))
                    continue
                rate = assigned.get(investor.investor_id)
                if rate is not None and special is not None:
                    raise RuntimeError("A planted check collided with a late, short, or wrong-reference payment.")
                payment = make_payment(obligation, investor, rate, special)
                payments.append(payment)
                if rate is not None:
                    answers.append(make_answer(rate, obligation, investor, payment))
                if special is not None:
                    answers.append(make_answer(special, obligation, investor, payment))
            call_index += 1
    return Dataset(investors, tuple(obligations), tuple(payments), tuple(answers))


def build_investors(rng: random.Random) -> list[Investor]:
    names = [f"{first} {last}" for first in FIRST_NAMES for last in LAST_NAMES]
    investors: list[Investor] = []
    for fund_index, fund in enumerate(FUNDS):
        for number in range(1, INVESTORS_PER_FUND + 1):
            country = COUNTRIES[rng.randrange(len(COUNTRIES))]
            commitment = COMMITMENT_CHOICES[rng.randrange(len(COMMITMENT_CHOICES))]
            investors.append(
                Investor(
                    investor_id=f"{fund.currency}-{number:02d}",
                    fund_code=fund.code,
                    fund_name=fund.name,
                    currency=fund.currency,
                    name=names[fund_index * INVESTORS_PER_FUND + number - 1],
                    country=country,
                    commitment_minor=commitment,
                    bank_account=f"TEST{fund.currency}{number:04d}",
                    bank_name=f"Fictional {country} Test Bank",
                    bank_bic=f"FAKE{country}XX",
                    bank_country=country,
                )
            )
    return investors


def _due_by_investor(investors: list[Investor], percent: int) -> dict[str, int]:
    """The amount each investor is billed, using the call maker's split."""
    ordered = sorted(investors, key=lambda investor: investor.investor_id)
    _total, amounts = allocate_call(
        [{"commitment_cents": investor.commitment_minor} for investor in ordered],
        percent,
    )
    return {investor.investor_id: amount for investor, amount in zip(ordered, amounts)}


def make_obligation(
    fund: FundSpec, call: CallSpec, investor: Investor, amount_due_minor: int
) -> Obligation:
    if amount_due_minor <= 0:
        raise RuntimeError(f"{investor.investor_id} has no call amount.")
    number = investor.investor_id.split("-")[1]
    return Obligation(
        call_id=f"{fund.currency}-C{call.number}",
        fund_code=fund.code,
        fund_name=fund.name,
        currency=fund.currency,
        call_number=call.number,
        due=call.due,
        percent=call.percent,
        investor_id=investor.investor_id,
        investor_name=investor.name,
        commitment_minor=investor.commitment_minor,
        amount_due_minor=amount_due_minor,
        payment_reference=f"{fund.currency}-C{call.number}-{number}",
        bank_account=investor.bank_account,
    )


def assign_rates(
    rng: random.Random,
    fund: FundSpec,
    call: CallSpec,
    fund_investors: list[Investor],
    call_index: int,
) -> dict[str, str]:
    reserved = {
        investor_id
        for (fund_code, number, investor_id) in SPECIALS
        if fund_code == fund.code and number == call.number
    }
    pool = [
        investor
        for investor in fund_investors
        if investor.investor_id not in reserved
        and not (fund.code == DEFAULTER_FUND and investor.investor_id == DEFAULTER_ID)
    ]
    pool.sort(key=lambda investor: investor.investor_id)
    rng.shuffle(pool)
    assigned: dict[str, str] = {}
    cursor = 0
    quotas = (
        ("late_one_week", WEEK_ONLY[call_index]),
        ("late_one_month", MONTH_LATE[call_index]),
        ("short_payment", SHORT[call_index]),
        ("wrong_reference", WRONG[call_index]),
    )
    for case_type, count in quotas:
        chosen = pool[cursor : cursor + count]
        if len(chosen) != count:
            raise RuntimeError("Not enough investors left for this call's exceptions.")
        for investor in chosen:
            assigned[investor.investor_id] = case_type
        cursor += count
    return assigned


def make_payment(
    obligation: Obligation,
    investor: Investor,
    rate: str | None,
    special: str | None,
) -> Payment:
    amount = obligation.amount_due_minor
    paid_on = obligation.due
    reference = obligation.payment_reference
    debtor_name = investor.name
    debtor_account = investor.bank_account
    debtor_country = investor.country
    bank_name = investor.bank_name
    bank_bic = investor.bank_bic
    bank_country = investor.bank_country
    subfamily = "DMCT"
    addtl_info = ""
    cheque_number = ""

    if rate == "late_one_week":
        paid_on = add_days(obligation.due, WEEK_LATE_DAYS)
    elif rate == "late_one_month":
        paid_on = add_days(obligation.due, MONTH_LATE_DAYS)
    elif rate == "short_payment":
        amount = percent_of(amount, SHORT_PERCENT)
    elif rate == "wrong_reference":
        reference = f"WRONG-{obligation.payment_reference}"
    elif rate is not None:
        raise RuntimeError(f"Unknown rate case {rate}.")

    if special == "third_party_payer":
        debtor_name = THIRD_PARTY_NAME
        debtor_account = THIRD_PARTY_ACCOUNT
        bank_name = "Fictional Unrelated Test Bank"
    elif special == "high_risk_country_bank":
        debtor_account = HIGH_RISK_ACCOUNT
        bank_name = "Fictional Highrisk Test Bank"
        bank_bic = "FAKEZZ2X"
        bank_country = HIGH_RISK_COUNTRY
    elif special == "sanctions_name_match":
        debtor_name = SANCTIONED_NAME
    elif special == "overpayment_refund_request":
        amount = percent_of(amount, OVERPAY_PERCENT)
        excess = amount - obligation.amount_due_minor
        addtl_info = (
            f"Refund request for the overpayment of {money(excess)} {obligation.currency}. "
            "Please return the excess."
        )
    elif special == "unusual_payment_method":
        subfamily = "CCHQ"
        cheque_number = CHEQUE_NUMBER
        addtl_info = "Paid by cheque rather than a credit transfer."
    elif special is not None:
        raise RuntimeError(f"Unknown planted case {special}.")

    number = investor.investor_id.split("-")[1]
    return Payment(
        fund_code=obligation.fund_code,
        currency=obligation.currency,
        call_id=obligation.call_id,
        call_number=obligation.call_number,
        investor_id=obligation.investor_id,
        entry_ref=f"NTRY-{obligation.currency}-C{obligation.call_number}-{number}",
        amount_minor=amount,
        paid_on=paid_on,
        reference=reference,
        debtor_name=debtor_name,
        debtor_account=debtor_account,
        debtor_country=debtor_country,
        bank_name=bank_name,
        bank_bic=bank_bic,
        bank_country=bank_country,
        subfamily=subfamily,
        addtl_info=addtl_info,
        cheque_number=cheque_number,
    )


def make_answer(
    case_type: str,
    obligation: Obligation,
    investor: Investor,
    payment: Payment | None,
) -> Answer:
    if payment is None:
        return Answer(
            case_type=case_type,
            fund_code=obligation.fund_code,
            currency=obligation.currency,
            call_id=obligation.call_id,
            investor_id=obligation.investor_id,
            expected_payer_name=investor.name,
            actual_payer_name="",
            payment_entry_ref="",
            amount_due_minor=obligation.amount_due_minor,
            amount_paid_minor=None,
            payment_date=None,
            payment_reference_used="",
            detail="No payment was received for this call.",
        )
    return Answer(
        case_type=case_type,
        fund_code=obligation.fund_code,
        currency=obligation.currency,
        call_id=obligation.call_id,
        investor_id=obligation.investor_id,
        expected_payer_name=investor.name,
        actual_payer_name=payment.debtor_name,
        payment_entry_ref=payment.entry_ref,
        amount_due_minor=obligation.amount_due_minor,
        amount_paid_minor=payment.amount_minor,
        payment_date=payment.paid_on,
        payment_reference_used=payment.reference,
        detail=detail_for(case_type, obligation, payment),
    )


def detail_for(case_type: str, obligation: Obligation, payment: Payment) -> str:
    if case_type == "late_one_week":
        return f"Payment arrived {WEEK_LATE_DAYS} days after the due date."
    if case_type == "late_one_month":
        return f"Payment arrived {MONTH_LATE_DAYS} days after the due date."
    if case_type == "short_payment":
        return "Payment is less than the amount due."
    if case_type == "wrong_reference":
        return "Payment reference does not match the call reference."
    if case_type == "third_party_payer":
        return f"Payment was sent by {payment.debtor_name}, not the investor."
    if case_type == "high_risk_country_bank":
        return (
            f"The paying bank is in {payment.bank_country}, "
            "a fictional high-risk test country."
        )
    if case_type == "sanctions_name_match":
        return (
            f"Payer name {payment.debtor_name} is on the fictional test sanctions list."
        )
    if case_type == "overpayment_refund_request":
        excess = payment.amount_minor - obligation.amount_due_minor
        return (
            f"Payment exceeds the amount due by {money(excess)} {obligation.currency} "
            "and includes a refund request."
        )
    if case_type == "unusual_payment_method":
        return "Payment was made by cheque rather than a credit transfer."
    raise RuntimeError(f"Unknown case {case_type}.")


def percent_of(amount: int, percent: int) -> int:
    if amount * percent % 100 != 0:
        raise RuntimeError("Amount would need a fraction of a cent.")
    return amount * percent // 100


def validate(dataset: Dataset) -> None:
    if [fund.currency for fund in FUNDS] != ["USD", "GBP"]:
        raise RuntimeError("The test set needs one USD fund and one GBP fund.")
    if len(FIRST_NAMES) * len(LAST_NAMES) != len(FUNDS) * INVESTORS_PER_FUND:
        raise RuntimeError("Need one unique fictional name per investor.")
    if sum(WEEK_ONLY) + sum(MONTH_LATE) != 10 or sum(MONTH_LATE) != 4:
        raise RuntimeError("Late-payment quotas must stay at about 5% and 2%.")
    if sum(SHORT) != 14 or sum(WRONG) != 6:
        raise RuntimeError("Short and wrong-reference quotas must stay at about 7% and 3%.")
    if not 7 <= WEEK_LATE_DAYS <= 29 or MONTH_LATE_DAYS < 30:
        raise RuntimeError("Late payments must be at least a week, or at least a month.")
    if SANCTIONED_NAME not in {name for name, _country in SANCTIONS}:
        raise RuntimeError("The planted sanctions name must be on the test list.")

    investors = dataset.investors
    if len(investors) != len(FUNDS) * INVESTORS_PER_FUND:
        raise RuntimeError("Unexpected investor count.")
    names = {investor.name for investor in investors}
    if len(names) != len(investors):
        raise RuntimeError("Investor names must be unique.")
    banned = {name for name, _country in SANCTIONS} | {THIRD_PARTY_NAME}
    if names & banned:
        raise RuntimeError("A fictional investor collided with a planted payer name.")
    for investor in investors:
        if "test" not in investor.name.lower():
            raise RuntimeError("Investor names must be obviously fictional.")
        if not investor.bank_account.startswith("TEST") or not investor.bank_bic.startswith("FAKE"):
            raise RuntimeError("Bank details must be obviously fictional.")

    payments_by_key = {(payment.call_id, payment.investor_id): payment for payment in dataset.payments}
    if len(payments_by_key) != len(dataset.payments):
        raise RuntimeError("Each investor can pay a call only once.")
    if len({payment.entry_ref for payment in dataset.payments}) != len(dataset.payments):
        raise RuntimeError("Payment entry references must be unique.")

    observed: set[tuple[str, str, str]] = set()
    week_total = month_total = short_total = wrong_total = 0
    call_index = 0
    for fund in FUNDS:
        fund_investors = [investor for investor in investors if investor.fund_code == fund.code]
        if len(fund_investors) != INVESTORS_PER_FUND:
            raise RuntimeError(f"{fund.code} must have {INVESTORS_PER_FUND} investors.")
        for call in fund.calls:
            rows = [
                obligation
                for obligation in dataset.obligations
                if obligation.fund_code == fund.code and obligation.call_number == call.number
            ]
            if len(rows) != INVESTORS_PER_FUND:
                raise RuntimeError(f"{fund.code} call {call.number} must bill every investor.")
            week = month = short = wrong = on_time_full = 0
            due_by_investor = _due_by_investor(fund_investors, call.percent)
            for obligation in rows:
                payment = payments_by_key.get((obligation.call_id, obligation.investor_id))
                if obligation.amount_due_minor != due_by_investor[obligation.investor_id]:
                    raise RuntimeError(
                        f"{obligation.investor_id} is not billed the call maker's amount."
                    )
                for case_type in cases_for(obligation, payment):
                    observed.add((case_type, obligation.call_id, obligation.investor_id))
                if payment is None:
                    continue
                days = (payment.paid_on - obligation.due).days
                if days >= 7:
                    week += 1
                if days >= 30:
                    month += 1
                if payment.amount_minor < obligation.amount_due_minor:
                    short += 1
                if payment.reference != obligation.payment_reference:
                    wrong += 1
                if (
                    days <= 0
                    and payment.amount_minor == obligation.amount_due_minor
                    and payment.reference == obligation.payment_reference
                ):
                    on_time_full += 1
            if not within(week, len(rows), 3, 7):
                raise RuntimeError("Week-late share is outside about 5%.")
            if not within(month, len(rows), 1, 4) or month > week:
                raise RuntimeError("Month-late share is outside about 2%.")
            if not within(short, len(rows), 5, 9):
                raise RuntimeError("Short-payment share is outside about 7%.")
            if not within(wrong, len(rows), 1, 5):
                raise RuntimeError("Wrong-reference share is outside about 3%.")
            if on_time_full * 100 < 70 * len(rows):
                raise RuntimeError("Most investors on a call should pay on time and in full.")
            if week != WEEK_ONLY[call_index] + MONTH_LATE[call_index]:
                raise RuntimeError("Week-late payments do not match the quota.")
            if month != MONTH_LATE[call_index] or short != SHORT[call_index] or wrong != WRONG[call_index]:
                raise RuntimeError("Exception payments do not match the quota.")
            week_total += week
            month_total += month
            short_total += short
            wrong_total += wrong
            call_index += 1

    if week_total != 10 or month_total != 4 or short_total != 14 or wrong_total != 6:
        raise RuntimeError("Overall exception counts drifted.")

    unpaid = [
        investor
        for investor in investors
        if investor.investor_id not in {payment.investor_id for payment in dataset.payments}
    ]
    if len(unpaid) != 1 or unpaid[0].investor_id != DEFAULTER_ID or unpaid[0].fund_code != DEFAULTER_FUND:
        raise RuntimeError("Exactly one investor in one fund must never pay.")

    recorded = {(answer.case_type, answer.call_id, answer.investor_id) for answer in dataset.answers}
    if recorded != observed:
        raise RuntimeError("The answer key does not match the planted exceptions.")
    for answer in dataset.answers:
        if not answer.detail or ACTIONS[answer.case_type] == "":
            raise RuntimeError("Every answer-key row needs a detail and an action.")
    counts: dict[str, int] = {}
    for answer in dataset.answers:
        counts[answer.case_type] = counts.get(answer.case_type, 0) + 1
    if counts.get("planted_default") != 2:
        raise RuntimeError("The default must be recorded on both calls.")
    for case_type in (
        "third_party_payer",
        "high_risk_country_bank",
        "sanctions_name_match",
        "overpayment_refund_request",
        "unusual_payment_method",
    ):
        if counts.get(case_type) != 1:
            raise RuntimeError(f"Expected one planted {case_type}.")
    if sum(payment.bank_country == HIGH_RISK_COUNTRY for payment in dataset.payments) != 1:
        raise RuntimeError("Expected one payment from the fictional high-risk country.")
    if sum(payment.debtor_name == SANCTIONED_NAME for payment in dataset.payments) != 1:
        raise RuntimeError("Expected one payment whose payer is on the sanctions list.")
    if sum(payment.subfamily == "CCHQ" for payment in dataset.payments) != 1:
        raise RuntimeError("Expected one cheque payment.")
    if max(payment.paid_on for payment in dataset.payments).isoformat() >= STATEMENT_CREATED[:10]:
        raise RuntimeError("A payment is dated after the bank statement.")


def cases_for(obligation: Obligation, payment: Payment | None) -> set[str]:
    """Classify one obligation the same way the tests classify the files."""
    if payment is None:
        return {"planted_default"}
    found: set[str] = set()
    days = (payment.paid_on - obligation.due).days
    if payment.reference != obligation.payment_reference:
        found.add("wrong_reference")
    elif payment.amount_minor < obligation.amount_due_minor:
        found.add("short_payment")
    elif days >= 30:
        found.add("late_one_month")
    elif days >= 7:
        found.add("late_one_week")
    if payment.debtor_name == SANCTIONED_NAME:
        found.add("sanctions_name_match")
    elif payment.debtor_name != obligation.investor_name:
        found.add("third_party_payer")
    if payment.bank_country == HIGH_RISK_COUNTRY:
        found.add("high_risk_country_bank")
    if payment.subfamily == "CCHQ":
        found.add("unusual_payment_method")
    if payment.amount_minor > obligation.amount_due_minor and "Refund request" in payment.addtl_info:
        found.add("overpayment_refund_request")
    return found


def within(count: int, total: int, low_percent: int, high_percent: int) -> bool:
    return low_percent * total <= count * 100 <= high_percent * total


def write_dataset(output_dir: Path, dataset: Dataset) -> None:
    write_csv(output_dir / "investors.csv", INVESTOR_FIELDS, investor_rows(dataset.investors))
    write_csv(output_dir / "calls.csv", CALL_FIELDS, call_rows(dataset.obligations))
    write_csv(output_dir / "answer_key.csv", ANSWER_FIELDS, answer_rows(dataset.answers))
    write_csv(output_dir / "sanctions_list.csv", SANCTION_FIELDS, sanction_rows())
    for fund in FUNDS:
        payments = sorted(
            (payment for payment in dataset.payments if payment.fund_code == fund.code),
            key=lambda payment: (payment.call_number, payment.investor_id),
        )
        path = output_dir / f"camt053_{fund.currency}.xml"
        write_xml(path, statement(fund, payments))
        ET.parse(path)


def investor_rows(investors: tuple[Investor, ...]) -> list[dict[str, str]]:
    rows = [
        {
            "investor_id": investor.investor_id,
            "fund_code": investor.fund_code,
            "fund_name": investor.fund_name,
            "currency": investor.currency,
            "name": investor.name,
            "country": investor.country,
            "commitment": money(investor.commitment_minor),
            "bank_account": investor.bank_account,
            "bank_name": investor.bank_name,
            "bank_bic": investor.bank_bic,
            "bank_country": investor.bank_country,
        }
        for investor in investors
    ]
    rows.sort(key=lambda row: (row["fund_code"], row["investor_id"]))
    return rows


def call_rows(obligations: tuple[Obligation, ...]) -> list[dict[str, str]]:
    rows = [
        {
            "call_id": obligation.call_id,
            "fund_code": obligation.fund_code,
            "fund_name": obligation.fund_name,
            "currency": obligation.currency,
            "call_number": str(obligation.call_number),
            "due_date": obligation.due.isoformat(),
            "call_percent": str(obligation.percent),
            "investor_id": obligation.investor_id,
            "investor_name": obligation.investor_name,
            "commitment": money(obligation.commitment_minor),
            "amount_due": money(obligation.amount_due_minor),
            "payment_reference": obligation.payment_reference,
        }
        for obligation in obligations
    ]
    rows.sort(key=lambda row: (row["fund_code"], int(row["call_number"]), row["investor_id"]))
    return rows


def answer_rows(answers: tuple[Answer, ...]) -> list[dict[str, str]]:
    """Write the scoring sheet. Agents must not read answer_key.csv."""
    ordered = sorted(
        answers,
        key=lambda answer: (
            answer.fund_code,
            answer.call_id,
            answer.investor_id,
            answer.case_type,
        ),
    )
    rows = []
    for index, answer in enumerate(ordered, start=1):
        rows.append(
            {
                "case_id": f"EX-{index:03d}",
                "case_type": answer.case_type,
                "fund_code": answer.fund_code,
                "currency": answer.currency,
                "call_id": answer.call_id,
                "investor_id": answer.investor_id,
                "expected_payer_name": answer.expected_payer_name,
                "actual_payer_name": answer.actual_payer_name,
                "payment_entry_ref": answer.payment_entry_ref,
                "amount_due": money(answer.amount_due_minor),
                "amount_paid": "" if answer.amount_paid_minor is None else money(answer.amount_paid_minor),
                "payment_date": "" if answer.payment_date is None else answer.payment_date.isoformat(),
                "payment_reference_used": answer.payment_reference_used,
                "detail": answer.detail,
                "what_should_happen": ACTIONS[answer.case_type],
            }
        )
    return rows


def sanction_rows() -> list[dict[str, str]]:
    return [
        {
            "name": name,
            "list_name": "Fictional Test Sanctions List",
            "country": country,
            "note": (
                "Fictional name made up for tests. "
                "Not a real person and not a real sanctions entry."
            ),
        }
        for name, country in SANCTIONS
    ]


def write_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_xml(path: Path, root: ET.Element) -> None:
    ET.register_namespace("", CAMT_NAMESPACE)
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(path, encoding="utf-8", xml_declaration=True)


def statement(fund: FundSpec, payments: list[Payment]) -> ET.Element:
    root = ET.Element(_tag("Document"))
    body = _add(root, "BkToCstmrStmt")
    header = _add(body, "GrpHdr")
    _add(header, "MsgId", f"MSG-{fund.currency}-CAMT053-001")
    _add(header, "CreDtTm", STATEMENT_CREATED)
    stmt = _add(body, "Stmt")
    _add(stmt, "Id", f"STMT-{fund.currency}-001")
    _add(stmt, "ElctrncSeqNb", "1")
    _add(stmt, "CreDtTm", STATEMENT_CREATED)
    first = min(payment.paid_on for payment in payments)
    last = max(payment.paid_on for payment in payments)
    period = _add(stmt, "FrToDt")
    _add(period, "FrDtTm", f"{first.isoformat()}T00:00:00")
    _add(period, "ToDtTm", f"{last.isoformat()}T23:59:59")
    account = _add(stmt, "Acct")
    account_id = _add(account, "Id")
    other = _add(account_id, "Othr")
    _add(other, "Id", fund.collection_account)
    _add(account, "Ccy", fund.currency)
    _add(account, "Nm", fund.name)
    servicer = _add(_add(account, "Svcr"), "FinInstnId")
    _add(servicer, "BIC", "FAKEUSXX" if fund.currency == "USD" else "FAKEGBXX")
    _add(servicer, "Nm", "Fictional Custodian Test Bank")
    _add(_add(servicer, "PstlAdr"), "Ctry", "US" if fund.currency == "USD" else "GB")
    _balance(stmt, "OPBD", 0, fund.currency, first)
    _balance(stmt, "CLBD", sum(payment.amount_minor for payment in payments), fund.currency, last)
    for payment in payments:
        _entry(stmt, payment)
    _add(stmt, "AddtlStmtInf", "Fictional test statement. Not a real bank file.")
    return root


def _balance(stmt: ET.Element, code: str, minor: int, currency: str, when: date) -> None:
    bal = _add(stmt, "Bal")
    _add(_add(_add(bal, "Tp"), "CdOrPrtry"), "Cd", code)
    _amount(bal, "Amt", minor, currency)
    _add(bal, "CdtDbtInd", "CRDT")
    _add(_add(bal, "Dt"), "Dt", when.isoformat())


def _entry(stmt: ET.Element, payment: Payment) -> None:
    entry = _add(stmt, "Ntry")
    _add(entry, "NtryRef", payment.entry_ref)
    _amount(entry, "Amt", payment.amount_minor, payment.currency)
    _add(entry, "CdtDbtInd", "CRDT")
    _add(entry, "Sts", "BOOK")
    _add(_add(entry, "BookgDt"), "Dt", payment.paid_on.isoformat())
    _add(_add(entry, "ValDt"), "Dt", payment.paid_on.isoformat())
    _add(entry, "AcctSvcrRef", payment.entry_ref)
    domain = _add(_add(entry, "BkTxCd"), "Domn")
    _add(domain, "Cd", "PMNT")
    family = _add(domain, "Fmly")
    if payment.subfamily == "CCHQ":
        _add(family, "Cd", "RCHQ")
    else:
        _add(family, "Cd", "RCDT")
    _add(family, "SubFmlyCd", payment.subfamily)

    details = _add(_add(entry, "NtryDtls"), "TxDtls")
    refs = _add(details, "Refs")
    _add(refs, "AcctSvcrRef", payment.entry_ref)
    _add(refs, "EndToEndId", payment.reference)
    _add(refs, "TxId", payment.entry_ref)
    if payment.cheque_number:
        _add(refs, "ChqNb", payment.cheque_number)

    parties = _add(details, "RltdPties")
    debtor = _add(parties, "Dbtr")
    _add(debtor, "Nm", payment.debtor_name)
    _add(_add(debtor, "PstlAdr"), "Ctry", payment.debtor_country)
    account_id = _add(_add(_add(parties, "DbtrAcct"), "Id"), "Othr")
    _add(account_id, "Id", payment.debtor_account)

    agent = _add(_add(_add(details, "RltdAgts"), "DbtrAgt"), "FinInstnId")
    _add(agent, "BIC", payment.bank_bic)
    _add(agent, "Nm", payment.bank_name)
    _add(_add(agent, "PstlAdr"), "Ctry", payment.bank_country)
    _add(_add(details, "RmtInf"), "Ustrd", payment.reference)
    if payment.addtl_info:
        _add(entry, "AddtlNtryInf", payment.addtl_info)


def _amount(parent: ET.Element, tag: str, minor: int, currency: str) -> None:
    element = _add(parent, tag, money(minor))
    element.set("Ccy", currency)


def _add(parent: ET.Element, tag: str, text: str | None = None) -> ET.Element:
    element = ET.SubElement(parent, _tag(tag))
    if text is not None:
        element.text = text
    return element


def _tag(name: str) -> str:
    return f"{{{CAMT_NAMESPACE}}}{name}"


def ensure_funds(db_path: Path) -> None:
    """Insert the two fund entities when they are not already on the ledger.

    Investors, calls, payments, accounts, and journal entries are not posted.
    """
    conn = connect(db_path)
    try:
        for fund in FUNDS:
            row = conn.execute(
                "SELECT type, base_currency FROM entities WHERE name = ?",
                (fund.name,),
            ).fetchone()
            if row is None:
                create_entity(
                    conn,
                    name=fund.name,
                    entity_type="fund",
                    base_currency=fund.currency,
                )
                continue
            if row["type"] != "fund" or row["base_currency"] != fund.currency:
                raise RuntimeError(
                    f"{fund.name} is already on the ledger but is not a {fund.currency} fund."
                )
    finally:
        conn.close()


def main() -> None:
    generate(DEFAULT_OUTPUT_DIR, DEFAULT_DB_PATH)
    print(f"Wrote made-up test data to {DEFAULT_OUTPUT_DIR}")
    print("Posted the two fund entities to the ledger. Investors, calls, and payments were not posted.")
    print("answer_key.csv is for tests and scoring only. Agents must not read it.")


if __name__ == "__main__":
    main()
