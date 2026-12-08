"""Append-only settings for a fund.

A setting is a new row. Nothing already stored is changed. The value in
force on a date is the latest row whose effective date is on or before
that date.
"""

from __future__ import annotations

import re
import sqlite3
from datetime import date

from ledger.db import require_id, require_text, utc_now
from ledger.entities import create_entity
from ledger.errors import UnknownEntity

_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

MINIMUM_NOTICE_BUSINESS_DAYS = "minimum_notice_business_days"
MAXIMUM_CALL_PERCENT = "maximum_call_percent"
CALL_LIMIT = "call_limit"
UNFUNDED_COMMITMENT = "unfunded_commitment"
RECEIVING_BANK_NAME = "receiving_bank_name"
RECEIVING_ACCOUNT_NUMBER = "receiving_account_number"
RECEIVING_BANK_BIC = "receiving_bank_bic"
RECEIVING_BANK_CURRENCY = "receiving_bank_currency"
HIGH_RISK_COUNTRIES = "high_risk_countries"
SANCTIONS_MATCH_THRESHOLD = "sanctions_match_threshold"
SANCTIONED_COUNTRIES = "sanctioned_countries"
FIRST_REMINDER_BUSINESS_DAYS = "first_reminder_business_days"
SECOND_REMINDER_BUSINESS_DAYS = "second_reminder_business_days"
GP_ESCALATION_BUSINESS_DAYS = "gp_escalation_business_days"
DEFAULT_INTEREST_RATE = "default_interest_rate"

# Chasing rules for the fictional test funds. The day counts are weekdays
# after a call's due date. The interest rate is a placeholder, not a figure.
CHASE_SOURCE_DOCUMENT = "TEST-LPA (placeholder, to confirm per fund agreement)"
CHASE_SETTINGS = (
    (FIRST_REMINDER_BUSINESS_DAYS, "1"),
    (SECOND_REMINDER_BUSINESS_DAYS, "5"),
    (GP_ESCALATION_BUSINESS_DAYS, "10"),
    (DEFAULT_INTEREST_RATE, "TO CONFIRM"),
)

# Cash controls for the fictional test funds. ZZ is a made-up high-risk country.
# The threshold is a percentage: 85 means a name score of 85 or more is a hit.
# Sanctioned countries are a separate list. Both test funds start with none,
# so a country on the name list is not treated as sanctioned.
CASH_SETTINGS = (
    (HIGH_RISK_COUNTRIES, "ZZ"),
    (SANCTIONS_MATCH_THRESHOLD, "85"),
    (SANCTIONED_COUNTRIES, ""),
)

# The capital-call rules recorded for the two fictional test funds.
CALL_SETTINGS = (
    (MINIMUM_NOTICE_BUSINESS_DAYS, "10"),
    (MAXIMUM_CALL_PERCENT, "25"),
    (CALL_LIMIT, UNFUNDED_COMMITMENT),
)

TEST_FUNDS = (
    ("Fictional Larkspur Test Fund I", "USD"),
    ("Fictional Bramble Test Fund I", "GBP"),
)

# Fictional accounts the two test funds receive capital into.
# The account numbers are the collection accounts on the made-up bank statements.
TEST_RECEIVING_ACCOUNTS = (
    (
        "Fictional Larkspur Test Fund I",
        "Fictional Custodian Test Bank",
        "TEST-COLLECTION-USD",
        "FAKEUSXX",
        "USD",
    ),
    (
        "Fictional Bramble Test Fund I",
        "Fictional Custodian Test Bank",
        "TEST-COLLECTION-GBP",
        "FAKEGBXX",
        "GBP",
    ),
)


def record_setting(
    conn: sqlite3.Connection,
    *,
    entity_id: int,
    setting_name: str,
    value: str,
    effective_date: str,
    source_document_reference: str,
    allow_blank: bool = False,
) -> int:
    """Append one fund setting and return its id.

    allow_blank stores an empty value. The sanctioned-country list uses that
    when a fund has no sanctioned countries.
    """
    owner_id = _existing_entity(conn, entity_id)
    name = require_text(setting_name, "setting_name")
    if allow_blank:
        if not isinstance(value, str):
            raise TypeError("value must be text.")
        stored_value = value.strip()
    else:
        stored_value = require_text(value, "value")
    effective = _date_text(effective_date, "effective_date")
    source = require_text(source_document_reference, "source_document_reference")
    with conn:
        cursor = conn.execute(
            """
            INSERT INTO fund_settings (
                entity_id, setting_name, value, effective_date,
                source_document_reference, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (owner_id, name, stored_value, effective, source, utc_now()),
        )
    if cursor.lastrowid is None:
        raise RuntimeError("SQLite did not return an id for the fund setting.")
    return int(cursor.lastrowid)


def setting_value(
    conn: sqlite3.Connection,
    entity_id: int,
    setting_name: str,
    on_date: str,
) -> str | None:
    """Return the setting value in force on on_date, or None when there is none."""
    owner_id = require_id(entity_id, "entity_id")
    name = require_text(setting_name, "setting_name")
    effective = _date_text(on_date, "on_date")
    row = conn.execute(
        """
        SELECT value
        FROM fund_settings
        WHERE entity_id = ? AND setting_name = ? AND effective_date <= ?
        ORDER BY effective_date DESC, id DESC
        LIMIT 1
        """,
        (owner_id, name, effective),
    ).fetchone()
    if row is None:
        return None
    return str(row["value"])


def record_call_settings(
    conn: sqlite3.Connection,
    entity_id: int,
    *,
    fund_name: str,
    effective_date: str = "2026-01-01",
) -> None:
    """Record the three capital-call settings once for this fund.

    A second call does not add another copy of a setting that is already there.
    """
    source = f"Fictional test LPA for {require_text(fund_name, 'fund_name')}, section 5"
    for setting_name, value in CALL_SETTINGS:
        already = conn.execute(
            """
            SELECT id FROM fund_settings
            WHERE entity_id = ? AND setting_name = ?
            LIMIT 1
            """,
            (entity_id, setting_name),
        ).fetchone()
        if already is not None:
            continue
        record_setting(
            conn,
            entity_id=entity_id,
            setting_name=setting_name,
            value=value,
            effective_date=effective_date,
            source_document_reference=source,
        )


def record_receiving_account(
    conn: sqlite3.Connection,
    entity_id: int,
    *,
    fund_name: str,
    bank_name: str,
    account_number: str,
    bic: str,
    currency: str,
    effective_date: str = "2026-01-01",
) -> None:
    """Record the fund's own receiving bank account once.

    A second call does not add another copy of a setting that is already there.
    Notices pay this account, not an investor's own bank.
    """
    source = f"Fictional test collection account for {require_text(fund_name, 'fund_name')}"
    stored = (
        (RECEIVING_BANK_NAME, bank_name),
        (RECEIVING_ACCOUNT_NUMBER, account_number),
        (RECEIVING_BANK_BIC, bic),
        (RECEIVING_BANK_CURRENCY, currency),
    )
    for setting_name, value in stored:
        already = conn.execute(
            """
            SELECT id FROM fund_settings
            WHERE entity_id = ? AND setting_name = ?
            LIMIT 1
            """,
            (entity_id, setting_name),
        ).fetchone()
        if already is not None:
            continue
        record_setting(
            conn,
            entity_id=entity_id,
            setting_name=setting_name,
            value=value,
            effective_date=effective_date,
            source_document_reference=source,
        )


def record_cash_settings(
    conn: sqlite3.Connection,
    entity_id: int,
    *,
    fund_name: str,
    effective_date: str = "2026-01-01",
) -> None:
    """Record the cash settings once.

    The high-risk list includes the fictional country ZZ. The sanctioned-country
    list is empty. A second call does not add another copy of a setting that
    is already there.
    """
    source = (
        f"Fictional test compliance policy for {require_text(fund_name, 'fund_name')}"
    )
    for setting_name, value in CASH_SETTINGS:
        already = conn.execute(
            """
            SELECT id FROM fund_settings
            WHERE entity_id = ? AND setting_name = ?
            LIMIT 1
            """,
            (entity_id, setting_name),
        ).fetchone()
        if already is not None:
            continue
        record_setting(
            conn,
            entity_id=entity_id,
            setting_name=setting_name,
            value=value,
            effective_date=effective_date,
            source_document_reference=source,
            allow_blank=(value == ""),
        )


def record_chase_settings(
    conn: sqlite3.Connection,
    entity_id: int,
    *,
    effective_date: str = "2026-01-01",
) -> None:
    """Record the chasing settings once.

    A second call does not add another copy of a setting that is already there.
    The source line is a placeholder until each fund agreement is confirmed.
    """
    for setting_name, value in CHASE_SETTINGS:
        already = conn.execute(
            """
            SELECT id FROM fund_settings
            WHERE entity_id = ? AND setting_name = ?
            LIMIT 1
            """,
            (entity_id, setting_name),
        ).fetchone()
        if already is not None:
            continue
        record_setting(
            conn,
            entity_id=entity_id,
            setting_name=setting_name,
            value=value,
            effective_date=effective_date,
            source_document_reference=CHASE_SOURCE_DOCUMENT,
        )


def record_test_fund_call_settings(conn: sqlite3.Connection) -> None:
    """Record the capital-call settings on both fictional test funds.

    The fund entity is created first when it is not already on the ledger.
    """
    for fund_name, currency in TEST_FUNDS:
        row = conn.execute(
            "SELECT id, type, base_currency FROM entities WHERE name = ?",
            (fund_name,),
        ).fetchone()
        if row is None:
            entity_id = create_entity(
                conn,
                name=fund_name,
                entity_type="fund",
                base_currency=currency,
            )
        else:
            if row["type"] != "fund" or row["base_currency"] != currency:
                raise RuntimeError(
                    f"{fund_name} is on the ledger but is not a {currency} fund."
                )
            entity_id = int(row["id"])
        record_call_settings(conn, entity_id, fund_name=fund_name)
        for (
            account_fund,
            bank_name,
            account_number,
            bic,
            account_currency,
        ) in TEST_RECEIVING_ACCOUNTS:
            if account_fund == fund_name:
                record_receiving_account(
                    conn,
                    entity_id,
                    fund_name=fund_name,
                    bank_name=bank_name,
                    account_number=account_number,
                    bic=bic,
                    currency=account_currency,
                )
        record_chase_settings(conn, entity_id)


def _existing_entity(conn: sqlite3.Connection, entity_id: int) -> int:
    owner_id = require_id(entity_id, "entity_id")
    row = conn.execute("SELECT id FROM entities WHERE id = ?", (owner_id,)).fetchone()
    if row is None:
        raise UnknownEntity(owner_id)
    return owner_id


def _date_text(value: object, field: str) -> str:
    text = require_text(value, field) if isinstance(value, str) else None
    if text is None or _DATE.fullmatch(text) is None:
        raise ValueError(f"{field} must be a date in YYYY-MM-DD form.")
    try:
        date.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"{field} must be a real date in YYYY-MM-DD form.") from exc
    return text
