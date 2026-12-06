"""Prove the ledger rejects a bad entry, blocks changes, and can reverse a posted one."""

import json
import sqlite3
from pathlib import Path

import pytest

from ledger import (
    DEFAULT_DB_PATH,
    JournalLine,
    UnbalancedEntry,
    connect,
    create_account,
    post_entry,
    post_reversal,
    record_proof,
)


@pytest.fixture
def conn(tmp_path: Path):
    connection = connect(tmp_path / "fund.db")
    yield connection
    connection.close()


def test_default_database_file_is_data_fund_db() -> None:
    assert DEFAULT_DB_PATH == Path(__file__).resolve().parent.parent / "data" / "fund.db"


def test_unbalanced_entry_is_rejected(conn: sqlite3.Connection) -> None:
    cash = create_account(conn, "Cash")
    capital = create_account(conn, "Called capital")

    with pytest.raises(UnbalancedEntry) as raised:
        post_entry(
            conn,
            entry_date="2026-04-01",
            description="Broken capital call",
            made_by="capital-call-agent",
            lines=[
                JournalLine(account_id=cash, debit=500, credit=0),
                JournalLine(account_id=capital, debit=0, credit=400),
            ],
        )

    assert raised.value.debits == 500
    assert raised.value.credits == 400
    assert _count(conn, "journal_entries") == 0
    assert _count(conn, "journal_lines") == 0


def test_update_and_delete_are_blocked(conn: sqlite3.Connection) -> None:
    cash = create_account(conn, "Cash")
    capital = create_account(conn, "Called capital")
    entry_id = post_entry(
        conn,
        entry_date="2026-04-01",
        description="Capital call for made-up Fund I",
        made_by="capital-call-agent",
        lines=[
            JournalLine(account_id=cash, debit=500, credit=0),
            JournalLine(account_id=capital, debit=0, credit=500),
        ],
    )
    line_id = conn.execute(
        "SELECT id FROM journal_lines WHERE journal_entry_id = ? ORDER BY id LIMIT 1",
        (entry_id,),
    ).fetchone()["id"]
    proof_id = record_proof(
        conn,
        task_id="task-1",
        agent_name="capital-call-agent",
        task_type="capital_call",
        inputs={"fund": "Made-up Fund I", "amount": 500},
        checks_run=["entry balances"],
        result="posted",
    )
    proof = conn.execute(
        "SELECT inputs, checks_run, ai_model, approver, timestamp FROM proof_of_work WHERE id = ?",
        (proof_id,),
    ).fetchone()
    assert json.loads(proof["inputs"]) == {"fund": "Made-up Fund I", "amount": 500}
    assert json.loads(proof["checks_run"]) == ["entry balances"]
    assert proof["ai_model"] == "none"
    assert proof["approver"] == "none"
    assert proof["timestamp"]

    attempts = [
        ("UPDATE accounts SET name = 'Renamed' WHERE id = ?", (cash,)),
        ("DELETE FROM accounts WHERE id = ?", (cash,)),
        ("UPDATE journal_entries SET description = 'Changed' WHERE id = ?", (entry_id,)),
        ("DELETE FROM journal_entries WHERE id = ?", (entry_id,)),
        ("UPDATE journal_lines SET debit = 1 WHERE id = ?", (line_id,)),
        ("DELETE FROM journal_lines WHERE id = ?", (line_id,)),
        ("UPDATE proof_of_work SET result = 'changed' WHERE id = ?", (proof_id,)),
        ("DELETE FROM proof_of_work WHERE id = ?", (proof_id,)),
    ]
    for sql, params in attempts:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute(sql, params)
        conn.rollback()

    description = conn.execute(
        "SELECT description FROM journal_entries WHERE id = ?",
        (entry_id,),
    ).fetchone()["description"]
    assert description == "Capital call for made-up Fund I"
    assert _count(conn, "accounts") == 2
    assert _count(conn, "journal_entries") == 1
    assert _count(conn, "journal_lines") == 2
    assert _count(conn, "proof_of_work") == 1


def test_reversal_cancels_the_original_entry(conn: sqlite3.Connection) -> None:
    cash = create_account(conn, "Cash")
    northwind = create_account(conn, "Northwind capital called")
    harborside = create_account(conn, "Harborside capital called")
    original_id = post_entry(
        conn,
        entry_date="2026-04-01",
        description="Capital call for made-up Fund I",
        made_by="capital-call-agent",
        lines=[
            JournalLine(account_id=cash, debit=500, credit=0),
            JournalLine(account_id=northwind, debit=0, credit=200),
            JournalLine(account_id=harborside, debit=0, credit=300),
        ],
    )

    reversal_id = post_reversal(
        conn,
        entry_id=original_id,
        entry_date="2026-04-02",
        made_by="fund-controller",
    )

    assert reversal_id != original_id
    original = conn.execute(
        "SELECT description, made_by, reverses_entry_id FROM journal_entries WHERE id = ?",
        (original_id,),
    ).fetchone()
    assert original["description"] == "Capital call for made-up Fund I"
    assert original["made_by"] == "capital-call-agent"
    assert original["reverses_entry_id"] is None

    reversal = conn.execute(
        "SELECT description, made_by, reverses_entry_id FROM journal_entries WHERE id = ?",
        (reversal_id,),
    ).fetchone()
    assert reversal["made_by"] == "fund-controller"
    assert reversal["reverses_entry_id"] == original_id
    assert reversal["description"] == (
        f"Reversal of entry {original_id}: Capital call for made-up Fund I"
    )

    reversal_lines = conn.execute(
        """
        SELECT account_id, debit, credit
        FROM journal_lines
        WHERE journal_entry_id = ?
        ORDER BY id
        """,
        (reversal_id,),
    ).fetchall()
    assert [(row["account_id"], row["debit"], row["credit"]) for row in reversal_lines] == [
        (cash, 0, 500),
        (northwind, 200, 0),
        (harborside, 300, 0),
    ]

    nets = conn.execute(
        """
        SELECT account_id, SUM(debit) AS debits, SUM(credit) AS credits
        FROM journal_lines
        GROUP BY account_id
        """
    ).fetchall()
    assert nets
    for row in nets:
        assert row["debits"] == row["credits"]


def _count(conn: sqlite3.Connection, table: str) -> int:
    if table not in {"accounts", "journal_entries", "journal_lines", "proof_of_work"}:
        raise ValueError(table)
    return int(conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()["n"])
