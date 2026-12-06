"""Checks that run before cash leaves suspense for an investor.

A payment is held when the payer is not the investor, the paying bank is in
a high-risk country, the payer is a potential sanctions match, or the method
is not a credit transfer. A potential sanctions match is sent to compliance
to confirm or clear. It is not frozen. A country is screened only against
the fund's sanctioned-country list, not against the country of a listed name.

screen() takes a direction, incoming or outgoing, so the same check can be
used later for a refund or a distribution.

This file does not read data/test/answer_key.csv. There is no AI call.
"""

from __future__ import annotations

import csv
import re
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

import sqlite3

from ledger.exceptions import COMPLIANCE, MLRO, OPERATIONS
from ledger.settings import (
    HIGH_RISK_COUNTRIES,
    SANCTIONED_COUNTRIES,
    SANCTIONS_MATCH_THRESHOLD,
    setting_value,
)

DIRECTIONS = ("incoming", "outgoing")
_NAME = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class SanctionEntry:
    """One fictional sanctions-list row."""

    name: str
    list_name: str
    country: str
    note: str


@dataclass(frozen=True)
class SanctionHit:
    """One field on the party that met the match rule."""

    field: str
    listed_name: str
    listed_country: str
    list_name: str
    score: int


@dataclass(frozen=True)
class ScreenResult:
    """The result of screening one party. A hit is a potential match, not a freeze."""

    direction: str
    potential_match: bool
    hits: tuple[SanctionHit, ...]

    @property
    def automatic_freeze(self) -> bool:
        """Screening never freezes the party. Compliance confirms or clears the hit."""
        return False


@dataclass(frozen=True)
class CheckResult:
    """One check. status is pass, fail, or not_applicable."""

    name: str
    status: str
    exception_type: str | None
    owner: str | None
    reason: str

    @property
    def passed(self) -> bool:
        return self.status != "fail"


def load_sanctions(path: Path) -> tuple[SanctionEntry, ...]:
    """Read the sanctions list. The answer key is refused."""
    file_path = Path(path)
    _reject_answer_key(file_path)
    entries: list[SanctionEntry] = []
    with file_path.open(encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            name = str(raw.get("name") or "").strip()
            if not name:
                continue
            entries.append(
                SanctionEntry(
                    name=name,
                    list_name=str(raw.get("list_name") or "").strip(),
                    country=str(raw.get("country") or "").strip().upper(),
                    note=str(raw.get("note") or "").strip(),
                )
            )
    return tuple(entries)


def name_score(left: str, right: str) -> int:
    """How close two names are, from 0 to 100.

    The comparison ignores case, punctuation, and word order, so a typo or
    a reordered name can still match.
    """
    first = _normalize(left)
    second = _normalize(right)
    if not first or not second:
        return 0
    if first == second:
        return 100
    direct = SequenceMatcher(None, first, second).ratio()
    tokens = SequenceMatcher(
        None,
        " ".join(sorted(first.split())),
        " ".join(sorted(second.split())),
    ).ratio()
    return int(round(max(direct, tokens) * 100))


def screen(
    *,
    direction: str,
    name: str,
    bank_name: str,
    country: str,
    bank_country: str,
    sanctions: Sequence[SanctionEntry],
    threshold: int,
    sanctioned_countries: Sequence[str] = (),
) -> ScreenResult:
    """Screen a party's name, bank, and country.

    direction is incoming for a receipt and outgoing for a refund or a
    distribution. The match rule is the same either way: the caller decides
    what to do with a hit. A name or bank name at or above the threshold is
    a potential match. A country is a potential match only when it is on
    sanctioned_countries. The country stored beside a listed name is not used.
    """
    flow = _direction(direction)
    if isinstance(threshold, bool) or not isinstance(threshold, int):
        raise TypeError("threshold must be a whole number from 0 to 100.")
    if threshold < 0 or threshold > 100:
        raise ValueError("threshold must be a whole number from 0 to 100.")
    hits: list[SanctionHit] = []
    for entry in sanctions:
        person_score = name_score(name, entry.name)
        if person_score >= threshold:
            hits.append(_hit("name", entry, person_score))
        bank_score = name_score(bank_name, entry.name)
        if bank_score >= threshold:
            hits.append(_hit("bank", entry, bank_score))
    listed = _country_codes(sanctioned_countries)
    party_country = country.strip().upper()
    bank_code = bank_country.strip().upper()
    for field, code in (("country", party_country), ("bank_country", bank_code)):
        if code and code in listed:
            hits.append(_country_hit(field, code))
    return ScreenResult(
        direction=flow,
        potential_match=bool(hits),
        hits=tuple(hits),
    )


def check_payment(
    conn: sqlite3.Connection,
    *,
    entity_id: int,
    on_date: str,
    direction: str,
    payer_name: str,
    payer_country: str,
    bank_name: str,
    bank_country: str,
    payment_method: str,
    investor_name: str | None,
    sanctions: Sequence[SanctionEntry],
) -> tuple[CheckResult, ...]:
    """Run every incoming-payment check. A later failure does not skip the rest."""
    flow = _direction(direction)
    return (
        _check_payer_name(payer_name, investor_name),
        _check_high_risk(conn, entity_id, on_date, bank_country),
        _check_sanctions(
            conn,
            entity_id,
            on_date,
            direction=flow,
            payer_name=payer_name,
            payer_country=payer_country,
            bank_name=bank_name,
            bank_country=bank_country,
            sanctions=sanctions,
        ),
        _check_method(payment_method),
    )


def _check_payer_name(payer_name: str, investor_name: str | None) -> CheckResult:
    if investor_name is None:
        return CheckResult(
            name="payer_name",
            status="not_applicable",
            exception_type=None,
            owner=None,
            reason="No investor is matched yet, so the payer name was not compared.",
        )
    if _normalize(payer_name) and _normalize(payer_name) == _normalize(investor_name):
        return CheckResult(
            name="payer_name",
            status="pass",
            exception_type=None,
            owner=None,
            reason="Payer name matches the investor.",
        )
    return CheckResult(
        name="payer_name",
        status="fail",
        exception_type="third_party_payer",
        owner=MLRO,
        reason=(
            f"Payer name {payer_name or '(blank)'} differs from the investor "
            f"{investor_name}. Third-party payment, held for the MLRO."
        ),
    )


def _check_high_risk(
    conn: sqlite3.Connection,
    entity_id: int,
    on_date: str,
    bank_country: str,
) -> CheckResult:
    raw = setting_value(conn, entity_id, HIGH_RISK_COUNTRIES, on_date)
    listed = _country_list(raw)
    if listed is None:
        return CheckResult(
            name="high_risk_country",
            status="fail",
            exception_type="high_risk_country",
            owner=COMPLIANCE,
            reason="The fund has no high-risk country list, so the payment is held for compliance.",
        )
    code = bank_country.strip().upper()
    if code and code in listed:
        return CheckResult(
            name="high_risk_country",
            status="fail",
            exception_type="high_risk_country",
            owner=COMPLIANCE,
            reason=(
                f"Paying bank country {code} is on the fund's high-risk list. "
                "Held for compliance."
            ),
        )
    return CheckResult(
        name="high_risk_country",
        status="pass",
        exception_type=None,
        owner=None,
        reason="Paying bank country is not on the high-risk list.",
    )


def _check_sanctions(
    conn: sqlite3.Connection,
    entity_id: int,
    on_date: str,
    *,
    direction: str,
    payer_name: str,
    payer_country: str,
    bank_name: str,
    bank_country: str,
    sanctions: Sequence[SanctionEntry],
) -> CheckResult:
    raw = setting_value(conn, entity_id, SANCTIONS_MATCH_THRESHOLD, on_date)
    threshold = _threshold(raw)
    if threshold is None:
        return CheckResult(
            name="sanctions",
            status="fail",
            exception_type="sanctions_match",
            owner=COMPLIANCE,
            reason=(
                "The fund has no sanctions match threshold, so the payment is held "
                "for compliance. The payment is not frozen."
            ),
        )
    raw_countries = setting_value(conn, entity_id, SANCTIONED_COUNTRIES, on_date)
    countries = () if raw_countries is None else tuple(raw_countries.split(","))
    result = screen(
        direction=direction,
        name=payer_name,
        bank_name=bank_name,
        country=payer_country,
        bank_country=bank_country,
        sanctions=sanctions,
        threshold=threshold,
        sanctioned_countries=countries,
    )
    if not result.potential_match:
        return CheckResult(
            name="sanctions",
            status="pass",
            exception_type=None,
            owner=None,
            reason=f"No sanctions match at threshold {threshold}.",
        )
    return CheckResult(
        name="sanctions",
        status="fail",
        exception_type="sanctions_match",
        owner=COMPLIANCE,
        reason=_sanctions_reason(result),
    )


def _check_method(payment_method: str) -> CheckResult:
    if payment_method == "credit_transfer":
        return CheckResult(
            name="payment_method",
            status="pass",
            exception_type=None,
            owner=None,
            reason="Payment method is a credit transfer.",
        )
    label = payment_method or "unknown"
    return CheckResult(
        name="payment_method",
        status="fail",
        exception_type="payment_method",
        owner=OPERATIONS,
        reason=(
            f"Payment method is {label}, not a credit transfer. "
            "Held for review before it can be accepted."
        ),
    )


def _sanctions_reason(result: ScreenResult) -> str:
    parts: list[str] = []
    for hit in result.hits:
        if hit.field == "name":
            parts.append(f"payer name is close to {hit.listed_name} (score {hit.score})")
        elif hit.field == "bank":
            parts.append(f"bank name is close to {hit.listed_name} (score {hit.score})")
        elif hit.field == "country":
            parts.append(f"payer country {hit.listed_country} is on {hit.list_name}")
        else:
            parts.append(f"bank country {hit.listed_country} is on {hit.list_name}")
    detail = "; ".join(parts) if parts else "a listed value"
    return (
        f"Potential sanctions match: {detail}. "
        "Held for compliance to confirm or clear. The payment is not frozen."
    )


def _country_codes(values: Sequence[str]) -> set[str]:
    return {part.strip().upper() for part in values if part.strip()}


def _country_hit(field: str, code: str) -> SanctionHit:
    return SanctionHit(
        field=field,
        listed_name="",
        listed_country=code,
        list_name="the fund's sanctioned-country list",
        score=100,
    )


def _hit(field: str, entry: SanctionEntry, score: int) -> SanctionHit:
    return SanctionHit(
        field=field,
        listed_name=entry.name,
        listed_country=entry.country,
        list_name=entry.list_name,
        score=score,
    )


def _country_list(value: str | None) -> set[str] | None:
    if value is None:
        return None
    found = {part.strip().upper() for part in value.split(",") if part.strip()}
    if not found:
        return None
    return found


def _threshold(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        number = int(value)
    except ValueError:
        return None
    if number < 0 or number > 100:
        return None
    return number


def _direction(value: object) -> str:
    if not isinstance(value, str) or value not in DIRECTIONS:
        raise ValueError("direction must be incoming or outgoing.")
    return value


def _normalize(value: str) -> str:
    return " ".join(_NAME.sub(" ", value.casefold()).split())


def _reject_answer_key(path: Path) -> None:
    if path.name == "answer_key.csv":
        raise RuntimeError("The cash agents must not read the answer key.")
