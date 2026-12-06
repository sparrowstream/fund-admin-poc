"""Append a proof-of-work row for something an agent did.

The row records the task, who did it, what they were given, which checks
ran, the result, which AI model was used (or "none"), and who approved it
(or "none"). Rows are insert-only.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence

from ledger.db import require_text, utc_now


def record_proof(
    conn: sqlite3.Connection,
    *,
    task_id: str,
    agent_name: str,
    task_type: str,
    inputs: str | Mapping[str, object] | Sequence[object],
    checks_run: str | Mapping[str, object] | Sequence[object],
    result: str,
    ai_model: str | None = None,
    approver: str | None = None,
) -> int:
    """Append one proof-of-work record and return its id."""
    with conn:
        cursor = conn.execute(
            """
            INSERT INTO proof_of_work (
                task_id, agent_name, task_type, inputs, checks_run,
                result, ai_model, approver, timestamp
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                require_text(task_id, "task_id"),
                require_text(agent_name, "agent_name"),
                require_text(task_type, "task_type"),
                _stored_text(inputs, "inputs"),
                _stored_text(checks_run, "checks_run"),
                require_text(result, "result"),
                _optional_name(ai_model, "ai_model"),
                _optional_name(approver, "approver"),
                utc_now(),
            ),
        )
    if cursor.lastrowid is None:
        raise RuntimeError("SQLite did not return an id for the proof of work.")
    return int(cursor.lastrowid)


def _optional_name(value: str | None, field: str) -> str:
    """Store a name, or the word none when there is no model or approver."""
    if value is None:
        return "none"
    return require_text(value, field)


def _stored_text(value: object, field: str) -> str:
    """Store plain text as-is, and lists or dicts as JSON text."""
    if isinstance(value, str):
        return require_text(value, field)
    if isinstance(value, (Mapping, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    raise TypeError(f"{field} must be text or a JSON-friendly list or dict.")
