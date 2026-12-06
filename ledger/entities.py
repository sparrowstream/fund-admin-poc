"""Record the entities whose books the ledger keeps.

Each entity is a fund, a PCC or ICC cell, a side pocket, a master, a feeder,
a parallel fund, a co-invest, an SPV, or a carry vehicle. It may name a
parent entity, such as a cell under an umbrella fund. The base currency is
the entity's own currency. Converting between currencies comes later.
"""

from __future__ import annotations

import re
import sqlite3

from ledger.db import ENTITY_TYPES, require_id, require_text, utc_now
from ledger.errors import UnknownEntity

_CURRENCY = re.compile(r"^[A-Z]{3}$")


def require_currency(value: object, field: str) -> str:
    """Return a 3-letter currency code in uppercase, such as USD, EUR, or GBP."""
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a 3-letter currency code.")
    text = value.strip().upper()
    if _CURRENCY.fullmatch(text) is None:
        raise ValueError(f"{field} must be a 3-letter currency code such as USD, EUR, or GBP.")
    return text


def create_entity(
    conn: sqlite3.Connection,
    *,
    name: str,
    entity_type: str,
    base_currency: str,
    parent_entity_id: int | None = None,
) -> int:
    """Append an entity and return its id. The row cannot be changed later."""
    cleaned_name = require_text(name, "name")
    if not isinstance(entity_type, str) or entity_type not in ENTITY_TYPES:
        allowed = ", ".join(ENTITY_TYPES)
        raise ValueError(f"entity_type must be one of: {allowed}.")
    currency = require_currency(base_currency, "base_currency")
    parent_id = _existing_parent(conn, parent_entity_id)
    with conn:
        cursor = conn.execute(
            """
            INSERT INTO entities (name, type, parent_entity_id, base_currency, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (cleaned_name, entity_type, parent_id, currency, utc_now()),
        )
    if cursor.lastrowid is None:
        raise RuntimeError("SQLite did not return an id for the new entity.")
    return int(cursor.lastrowid)


def _existing_parent(conn: sqlite3.Connection, parent_entity_id: int | None) -> int | None:
    if parent_entity_id is None:
        return None
    parent_id = require_id(parent_entity_id, "parent_entity_id")
    row = conn.execute("SELECT id FROM entities WHERE id = ?", (parent_id,)).fetchone()
    if row is None:
        raise UnknownEntity(parent_id)
    return parent_id
