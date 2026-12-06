"""Read a camt.053 bank statement into payments.

Each payment carries the amount, currency, value date, payer name, payer
bank and country, payment method, and payment reference. Credit entries are
incoming. Debit entries are outgoing.

This file does not read data/test/answer_key.csv. There is no AI call.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

_CREDIT_SUBFAMILIES = {"DMCT", "XBCT", "ESCT", "AUTT", "BOOK"}


@dataclass(frozen=True)
class StatementPayment:
    """One entry on a bank statement, in whole cents."""

    entry_ref: str
    amount_cents: int
    currency: str
    value_date: str
    payer_name: str
    payer_country: str
    payer_bank_name: str
    payer_bank_country: str
    payment_method: str
    reference: str
    direction: str


@dataclass(frozen=True)
class BankStatement:
    """The account a statement belongs to, and the payments on it."""

    statement_id: str
    account_id: str
    account_name: str
    currency: str
    payments: tuple[StatementPayment, ...]


def read_statement(path: Path) -> BankStatement:
    """Read one camt.053 file. Several statements are kept only when they are the same account."""
    file_path = Path(path)
    _reject_answer_key(file_path)
    root = ET.parse(file_path).getroot()
    body = _child(root, "BkToCstmrStmt")
    if body is None:
        raise ValueError("The file has no bank-to-customer statement.")
    parsed = [_statement(stmt) for stmt in _children(body, "Stmt")]
    if not parsed:
        raise ValueError("The file has no statement.")
    first = parsed[0]
    payments = list(first.payments)
    for other in parsed[1:]:
        same_account = (
            other.account_id == first.account_id
            and other.account_name == first.account_name
            and other.currency == first.currency
        )
        if not same_account:
            raise ValueError("The file contains statements for more than one account.")
        payments.extend(other.payments)
    return BankStatement(
        statement_id=first.statement_id,
        account_id=first.account_id,
        account_name=first.account_name,
        currency=first.currency,
        payments=tuple(payments),
    )


def _statement(stmt: ET.Element) -> BankStatement:
    account_id = _text(stmt, "Acct/Id/Othr/Id") or _text(stmt, "Acct/Id/IBAN")
    account_name = _text(stmt, "Acct/Nm")
    currency = _text(stmt, "Acct/Ccy").upper()
    if not account_id or not account_name or len(currency) != 3:
        raise ValueError("The statement account needs an id, a name, and a currency.")
    payments = [
        _payment(entry, currency, index)
        for index, entry in enumerate(_children(stmt, "Ntry"), start=1)
    ]
    return BankStatement(
        statement_id=_text(stmt, "Id"),
        account_id=account_id,
        account_name=account_name,
        currency=currency,
        payments=tuple(payments),
    )


def _payment(entry: ET.Element, statement_currency: str, index: int) -> StatementPayment:
    amount = _child(entry, "Amt")
    if amount is None or amount.text is None or not amount.text.strip():
        raise ValueError(f"Statement entry {index} has no amount.")
    currency = str(amount.attrib.get("Ccy") or statement_currency).strip().upper()
    cents = _cents(amount.text.strip(), currency)
    if cents <= 0:
        raise ValueError(f"Statement entry {index} amount must be greater than zero.")
    value_date = _value_date(entry, index)
    indicator = _text(entry, "CdtDbtInd").upper()
    if indicator == "CRDT":
        direction = "incoming"
    elif indicator == "DBIT":
        direction = "outgoing"
    else:
        raise ValueError(f"Statement entry {index} is neither a credit nor a debit.")
    details = _path(entry, "NtryDtls/TxDtls")
    entry_ref = (
        _text(entry, "NtryRef")
        or _text(entry, "AcctSvcrRef")
        or _text(details, "Refs/TxId")
        or f"NTRY-{index}"
    )
    reference = _text(details, "Refs/EndToEndId") or _text(details, "RmtInf/Ustrd")
    family = _text(entry, "BkTxCd/Domn/Fmly/Cd")
    subfamily = _text(entry, "BkTxCd/Domn/Fmly/SubFmlyCd")
    return StatementPayment(
        entry_ref=entry_ref,
        amount_cents=cents,
        currency=currency,
        value_date=value_date,
        payer_name=_text(details, "RltdPties/Dbtr/Nm"),
        payer_country=_text(details, "RltdPties/Dbtr/PstlAdr/Ctry").upper(),
        payer_bank_name=_text(details, "RltdAgts/DbtrAgt/FinInstnId/Nm"),
        payer_bank_country=_text(details, "RltdAgts/DbtrAgt/FinInstnId/PstlAdr/Ctry").upper(),
        payment_method=_payment_method(family, subfamily),
        reference=reference,
        direction=direction,
    )


def _payment_method(family: str, subfamily: str) -> str:
    """Map the bank transaction code to a payment method.

    A received credit transfer is a credit transfer. A cheque is not.
    """
    family_code = family.strip().upper()
    subfamily_code = subfamily.strip().upper()
    if family_code == "RCHQ" or subfamily_code == "CCHQ":
        return "cheque"
    if family_code == "RCDT" or subfamily_code in _CREDIT_SUBFAMILIES:
        return "credit_transfer"
    return "other"


def _value_date(entry: ET.Element, index: int) -> str:
    raw = _text(entry, "ValDt/Dt") or _text(entry, "ValDt/DtTm")[:10]
    try:
        return date.fromisoformat(raw).isoformat()
    except ValueError as exc:
        raise ValueError(
            f"Statement entry {index} needs a value date in YYYY-MM-DD form."
        ) from exc


def _cents(text: str, currency: str) -> int:
    try:
        amount = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError(f"Amount {text} {currency} is not a number.") from exc
    cents = amount * 100
    if cents != cents.to_integral_value():
        raise ValueError(f"Amount {text} {currency} is not a whole number of cents.")
    return int(cents)


def _children(element: ET.Element, name: str) -> list[ET.Element]:
    return [child for child in list(element) if _local(child.tag) == name]


def _child(element: ET.Element | None, name: str) -> ET.Element | None:
    if element is None:
        return None
    for child in list(element):
        if _local(child.tag) == name:
            return child
    return None


def _path(element: ET.Element | None, path: str) -> ET.Element | None:
    node = element
    for part in path.split("/"):
        node = _child(node, part)
        if node is None:
            return None
    return node


def _text(element: ET.Element | None, path: str) -> str:
    node = _path(element, path)
    if node is None or node.text is None:
        return ""
    return node.text.strip()


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _reject_answer_key(path: Path) -> None:
    if path.name == "answer_key.csv":
        raise RuntimeError("The cash agents must not read the answer key.")
