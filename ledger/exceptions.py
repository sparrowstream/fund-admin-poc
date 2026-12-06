"""Append-only exceptions for payments that need a person.

Each row is a new fact. A status change is another row that points at the
row it follows. The earlier row stays as it was. Nothing here is updated
or deleted.

The owner is operations, compliance, or the MLRO.
"""

from __future__ import annotations

import sqlite3

from ledger.db import require_id, require_text, utc_now
from ledger.errors import UnknownEntity

OPERATIONS = "operations"
COMPLIANCE = "compliance"
MLRO = "MLRO"
OWNERS = (OPERATIONS, COMPLIANCE, MLRO)


def record_exception(
    conn: sqlite3.Connection,
    *,
    exception_type: str,
    entity_id: int,
    investor_id: str | None,
    payment_ref: str | None,
    reason: str,
    owner: str,
    status: str,
    supersedes_id: int | None = None,
) -> int:
    """Append one exception and return its id."""
    owner_id = _existing_entity(conn, entity_id)
    prior_id = _existing_prior(conn, supersedes_id)
    with conn:
        cursor = conn.execute(
            """
            INSERT INTO exceptions (
                exception_type, entity_id, investor_id, payment_ref,
                reason, owner, status, recorded_at, supersedes_id
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                require_text(exception_type, "exception_type"),
                owner_id,
                _optional_text(investor_id, "investor_id"),
                _optional_text(payment_ref, "payment_ref"),
                require_text(reason, "reason"),
                _owner(owner),
                require_text(status, "status"),
                utc_now(),
                prior_id,
            ),
        )
    if cursor.lastrowid is None:
        raise RuntimeError("SQLite did not return an id for the exception.")
    return int(cursor.lastrowid)


def change_exception_status(
    conn: sqlite3.Connection,
    exception_id: int,
    *,
    status: str,
    reason: str | None = None,
) -> int:
    """Append a new status for an exception. The earlier row is left as it was.

    Record the change against the latest row. A row that already has a later
    status cannot grow a second branch.
    """
    parsed = require_id(exception_id, "exception_id")
    row = conn.execute(
        """
        SELECT exception_type, entity_id, investor_id, payment_ref, reason, owner
        FROM exceptions
        WHERE id = ?
        """,
        (parsed,),
    ).fetchone()
    if row is None:
        raise ValueError(f"No exception with id {parsed}.")
    later = conn.execute(
        "SELECT id FROM exceptions WHERE supersedes_id = ? LIMIT 1",
        (parsed,),
    ).fetchone()
    if later is not None:
        raise ValueError(
            "That exception already has a later status. "
            "Record the change on the latest row."
        )
    return record_exception(
        conn,
        exception_type=str(row["exception_type"]),
        entity_id=int(row["entity_id"]),
        investor_id=row["investor_id"],
        payment_ref=row["payment_ref"],
        reason=str(row["reason"]) if reason is None else reason,
        owner=str(row["owner"]),
        status=status,
        supersedes_id=parsed,
    )


def open_exceptions(
    conn: sqlite3.Connection,
    *,
    entity_id: int | None = None,
    payment_ref: str | None = None,
) -> list[sqlite3.Row]:
    """Return the latest row of each exception, oldest first.

    A row that has been followed by a status change is not included.
    """
    clauses = [
        "NOT EXISTS (SELECT 1 FROM exceptions AS later WHERE later.supersedes_id = e.id)"
    ]
    params: list[object] = []
    if entity_id is not None:
        clauses.append("e.entity_id = ?")
        params.append(require_id(entity_id, "entity_id"))
    if payment_ref is not None:
        clauses.append("e.payment_ref = ?")
        params.append(require_text(payment_ref, "payment_ref"))
    where = " AND ".join(clauses)
    return conn.execute(
        f"""
        SELECT e.id, e.exception_type, e.entity_id, e.investor_id, e.payment_ref,
               e.reason, e.owner, e.status, e.recorded_at, e.supersedes_id
        FROM exceptions AS e
        WHERE {where}
        ORDER BY e.id
        """,
        params,
    ).fetchall()


def _existing_entity(conn: sqlite3.Connection, entity_id: int) -> int:
    owner_id = require_id(entity_id, "entity_id")
    row = conn.execute("SELECT id FROM entities WHERE id = ?", (owner_id,)).fetchone()
    if row is None:
        raise UnknownEntity(owner_id)
    return owner_id


def _existing_prior(conn: sqlite3.Connection, supersedes_id: int | None) -> int | None:
    if supersedes_id is None:
        return None
    parsed = require_id(supersedes_id, "supersedes_id")
    row = conn.execute("SELECT id FROM exceptions WHERE id = ?", (parsed,)).fetchone()
    if row is None:
        raise ValueError(f"No exception with id {parsed}.")
    return parsed


def _owner(value: object) -> str:
    if not isinstance(value, str) or value not in OWNERS:
        allowed = ", ".join(OWNERS)
        raise ValueError(f"owner must be one of: {allowed}.")
    return value


def _optional_text(value: str | None, field: str) -> str | None:
    if value is None:
        return None
    return require_text(value, field)
