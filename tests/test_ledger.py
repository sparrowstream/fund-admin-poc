"""Prove the ledger rejects a bad entry, blocks changes, and can reverse a posted one."""

import json
import sqlite3
from pathlib import Path

import pytest

from ledger import (
    DEFAULT_DB_PATH,
    ForeignEntityLine,
    JournalEntryDraft,
    JournalLine,
    LinkedEntryMismatch,
    MixedCurrency,
    UnbalancedEntry,
    connect,
    create_account,
    create_entity,
    post_entry,
    post_linked_entries,
    post_reversal,
    record_proof,
)

_TABLES = {
    "entities",
    "accounts",
    "journal_entries",
    "journal_lines",
    "proof_of_work",
}


@pytest.fixture
def conn(tmp_path: Path):
    connection = connect(tmp_path / "fund.db")
    yield connection
    connection.close()


def test_default_database_file_is_data_fund_db() -> None:
    assert DEFAULT_DB_PATH == Path(__file__).resolve().parent.parent / "data" / "fund.db"


def test_unbalanced_entry_is_rejected(conn: sqlite3.Connection) -> None:
    fund = create_entity(
        conn,
        name="Made-up Fund I",
        entity_type="fund",
        base_currency="USD",
    )
    cash = create_account(conn, "Cash", entity_id=fund, currency="USD")
    capital = create_account(conn, "Called capital", entity_id=fund, currency="USD")

    with pytest.raises(UnbalancedEntry) as raised:
        post_entry(
            conn,
            entity_id=fund,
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
    fund = create_entity(
        conn,
        name="Made-up Fund I",
        entity_type="fund",
        base_currency="USD",
    )
    cash = create_account(conn, "Cash", entity_id=fund, currency="USD")
    capital = create_account(conn, "Called capital", entity_id=fund, currency="USD")
    entry_id = post_entry(
        conn,
        entity_id=fund,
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
        ("UPDATE entities SET name = 'Renamed' WHERE id = ?", (fund,)),
        ("DELETE FROM entities WHERE id = ?", (fund,)),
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

    entity_name = conn.execute(
        "SELECT name FROM entities WHERE id = ?",
        (fund,),
    ).fetchone()["name"]
    description = conn.execute(
        "SELECT description FROM journal_entries WHERE id = ?",
        (entry_id,),
    ).fetchone()["description"]
    assert entity_name == "Made-up Fund I"
    assert description == "Capital call for made-up Fund I"
    assert _count(conn, "entities") == 1
    assert _count(conn, "accounts") == 2
    assert _count(conn, "journal_entries") == 1
    assert _count(conn, "journal_lines") == 2
    assert _count(conn, "proof_of_work") == 1


def test_reversal_cancels_the_original_entry(conn: sqlite3.Connection) -> None:
    fund = create_entity(
        conn,
        name="Made-up Fund I",
        entity_type="fund",
        base_currency="USD",
    )
    cash = create_account(conn, "Cash", entity_id=fund, currency="USD")
    northwind = create_account(conn, "Northwind capital called", entity_id=fund, currency="USD")
    harborside = create_account(conn, "Harborside capital called", entity_id=fund, currency="USD")
    original_id = post_entry(
        conn,
        entity_id=fund,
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
        """
        SELECT description, made_by, reverses_entry_id, entity_id, link_id
        FROM journal_entries
        WHERE id = ?
        """,
        (original_id,),
    ).fetchone()
    assert original["description"] == "Capital call for made-up Fund I"
    assert original["made_by"] == "capital-call-agent"
    assert original["reverses_entry_id"] is None
    assert original["entity_id"] == fund
    assert original["link_id"] is None

    reversal = conn.execute(
        """
        SELECT description, made_by, reverses_entry_id, entity_id, link_id
        FROM journal_entries
        WHERE id = ?
        """,
        (reversal_id,),
    ).fetchone()
    assert reversal["made_by"] == "fund-controller"
    assert reversal["reverses_entry_id"] == original_id
    assert reversal["entity_id"] == fund
    assert reversal["link_id"] is None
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


def test_line_from_another_entity_is_rejected(conn: sqlite3.Connection) -> None:
    fund = create_entity(
        conn,
        name="Made-up PCC",
        entity_type="fund",
        base_currency="USD",
    )
    cell = create_entity(
        conn,
        name="Made-up Cell A",
        entity_type="cell",
        base_currency="USD",
        parent_entity_id=fund,
    )
    stored_cell = conn.execute(
        "SELECT type, parent_entity_id, base_currency FROM entities WHERE id = ?",
        (cell,),
    ).fetchone()
    assert stored_cell["type"] == "cell"
    assert stored_cell["parent_entity_id"] == fund
    assert stored_cell["base_currency"] == "USD"

    fund_cash = create_account(conn, "Cash", entity_id=fund, currency="USD")
    cell_cash = create_account(conn, "Cash", entity_id=cell, currency="USD")

    with pytest.raises(ForeignEntityLine) as raised:
        post_entry(
            conn,
            entity_id=fund,
            entry_date="2026-04-01",
            description="Call booked on the wrong cell",
            made_by="capital-call-agent",
            lines=[
                JournalLine(account_id=fund_cash, debit=500, credit=0),
                JournalLine(account_id=cell_cash, debit=0, credit=500),
            ],
        )

    assert raised.value.account_id == cell_cash
    assert raised.value.account_entity_id == cell
    assert raised.value.entry_entity_id == fund
    assert _count(conn, "journal_entries") == 0
    assert _count(conn, "journal_lines") == 0


def test_mixed_currencies_in_one_entry_are_rejected(conn: sqlite3.Connection) -> None:
    fund = create_entity(
        conn,
        name="Made-up Fund I",
        entity_type="fund",
        base_currency="USD",
    )
    usd_cash = create_account(conn, "Cash USD", entity_id=fund, currency="USD")
    eur_cash = create_account(conn, "Cash EUR", entity_id=fund, currency="EUR")

    with pytest.raises(MixedCurrency) as raised:
        post_entry(
            conn,
            entity_id=fund,
            entry_date="2026-04-01",
            description="Entry that mixes dollars and euros",
            made_by="capital-call-agent",
            lines=[
                JournalLine(account_id=usd_cash, debit=500, credit=0),
                JournalLine(account_id=eur_cash, debit=0, credit=500),
            ],
        )

    assert raised.value.currencies == frozenset({"USD", "EUR"})
    assert _count(conn, "journal_entries") == 0
    assert _count(conn, "journal_lines") == 0


def test_linked_pair_posts_together(conn: sqlite3.Connection) -> None:
    books = _master_and_feeder(conn)
    first_id, second_id = post_linked_entries(
        conn,
        first=_draft(
            books["feeder"],
            "Contribution to made-up master",
            [
                JournalLine(account_id=books["investment"], debit=1000, credit=0),
                JournalLine(account_id=books["feeder_cash"], debit=0, credit=1000),
            ],
        ),
        second=_draft(
            books["master"],
            "Contribution from made-up feeder",
            [
                JournalLine(account_id=books["master_cash"], debit=1000, credit=0),
                JournalLine(account_id=books["due_to_feeder"], debit=0, credit=1000),
            ],
        ),
    )

    assert first_id != second_id
    rows = conn.execute(
        "SELECT id, entity_id, link_id FROM journal_entries ORDER BY id"
    ).fetchall()
    assert [row["id"] for row in rows] == [first_id, second_id]
    assert rows[0]["entity_id"] == books["feeder"]
    assert rows[1]["entity_id"] == books["master"]
    assert rows[0]["link_id"] == rows[1]["link_id"]
    assert rows[0]["link_id"]

    totals = conn.execute(
        """
        SELECT journal_entry_id, SUM(debit) AS debits, SUM(credit) AS credits
        FROM journal_lines
        GROUP BY journal_entry_id
        ORDER BY journal_entry_id
        """
    ).fetchall()
    assert [(row["debits"], row["credits"]) for row in totals] == [(1000, 1000), (1000, 1000)]

    currencies = conn.execute(
        """
        SELECT DISTINCT account.currency AS currency
        FROM journal_lines AS line
        JOIN accounts AS account ON account.id = line.account_id
        """
    ).fetchall()
    assert [row["currency"] for row in currencies] == ["USD"]


def test_mismatched_linked_pair_is_rejected_and_saves_nothing(conn: sqlite3.Connection) -> None:
    books = _master_and_feeder(conn)
    master_eur_cash = create_account(conn, "Cash EUR", entity_id=books["master"], currency="EUR")
    master_eur_due = create_account(
        conn, "Due to feeder EUR", entity_id=books["master"], currency="EUR"
    )

    with pytest.raises(LinkedEntryMismatch):
        post_linked_entries(
            conn,
            first=_draft(
                books["feeder"],
                "Dollar contribution",
                [
                    JournalLine(account_id=books["investment"], debit=1000, credit=0),
                    JournalLine(account_id=books["feeder_cash"], debit=0, credit=1000),
                ],
            ),
            second=_draft(
                books["master"],
                "Euro receipt",
                [
                    JournalLine(account_id=master_eur_cash, debit=1000, credit=0),
                    JournalLine(account_id=master_eur_due, debit=0, credit=1000),
                ],
            ),
        )
    assert _count(conn, "journal_entries") == 0
    assert _count(conn, "journal_lines") == 0

    with pytest.raises(LinkedEntryMismatch):
        post_linked_entries(
            conn,
            first=_draft(
                books["feeder"],
                "Contribution of 1000",
                [
                    JournalLine(account_id=books["investment"], debit=1000, credit=0),
                    JournalLine(account_id=books["feeder_cash"], debit=0, credit=1000),
                ],
            ),
            second=_draft(
                books["master"],
                "Receipt of 900",
                [
                    JournalLine(account_id=books["master_cash"], debit=900, credit=0),
                    JournalLine(account_id=books["due_to_feeder"], debit=0, credit=900),
                ],
            ),
        )
    assert _count(conn, "journal_entries") == 0
    assert _count(conn, "journal_lines") == 0


def test_reversing_a_linked_pair_reverses_both_entries(conn: sqlite3.Connection) -> None:
    books = _master_and_feeder(conn)
    feeder_entry, master_entry = post_linked_entries(
        conn,
        first=_draft(
            books["feeder"],
            "Contribution to made-up master",
            [
                JournalLine(account_id=books["investment"], debit=1000, credit=0),
                JournalLine(account_id=books["feeder_cash"], debit=0, credit=1000),
            ],
        ),
        second=_draft(
            books["master"],
            "Contribution from made-up feeder",
            [
                JournalLine(account_id=books["master_cash"], debit=1000, credit=0),
                JournalLine(account_id=books["due_to_feeder"], debit=0, credit=1000),
            ],
        ),
    )
    original_link = conn.execute(
        "SELECT link_id FROM journal_entries WHERE id = ?",
        (feeder_entry,),
    ).fetchone()["link_id"]

    feeder_reversal = post_reversal(
        conn,
        entry_id=feeder_entry,
        entry_date="2026-04-02",
        made_by="fund-controller",
    )

    reversal = conn.execute(
        "SELECT entity_id, reverses_entry_id, link_id FROM journal_entries WHERE id = ?",
        (feeder_reversal,),
    ).fetchone()
    assert reversal["entity_id"] == books["feeder"]
    assert reversal["reverses_entry_id"] == feeder_entry
    assert reversal["link_id"] != original_link
    partner = conn.execute(
        """
        SELECT id, entity_id, reverses_entry_id
        FROM journal_entries
        WHERE link_id = ? AND id != ?
        """,
        (reversal["link_id"], feeder_reversal),
    ).fetchone()
    assert partner["entity_id"] == books["master"]
    assert partner["reverses_entry_id"] == master_entry
    assert _count(conn, "journal_entries") == 4

    original_feeder = conn.execute(
        "SELECT description, link_id FROM journal_entries WHERE id = ?",
        (feeder_entry,),
    ).fetchone()
    assert original_feeder["description"] == "Contribution to made-up master"
    assert original_feeder["link_id"] == original_link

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


def _master_and_feeder(conn: sqlite3.Connection) -> dict[str, int]:
    master = create_entity(
        conn,
        name="Made-up Master I",
        entity_type="master",
        base_currency="USD",
    )
    feeder = create_entity(
        conn,
        name="Made-up Feeder I",
        entity_type="feeder",
        base_currency="USD",
        parent_entity_id=master,
    )
    return {
        "master": master,
        "feeder": feeder,
        "master_cash": create_account(conn, "Cash", entity_id=master, currency="USD"),
        "due_to_feeder": create_account(conn, "Due to feeder", entity_id=master, currency="USD"),
        "feeder_cash": create_account(conn, "Cash", entity_id=feeder, currency="USD"),
        "investment": create_account(conn, "Investment in master", entity_id=feeder, currency="USD"),
    }


def _draft(entity_id: int, description: str, lines: list[JournalLine]) -> JournalEntryDraft:
    return JournalEntryDraft(
        entity_id=entity_id,
        entry_date="2026-04-01",
        description=description,
        made_by="capital-call-agent",
        lines=tuple(lines),
    )


def _count(conn: sqlite3.Connection, table: str) -> int:
    if table not in _TABLES:
        raise ValueError(table)
    return int(conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()["n"])
