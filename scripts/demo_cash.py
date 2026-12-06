"""Post both calls for both test funds and apply both bank statements.

The calls are approved by a named GP. Each bank receipt is posted to cash
suspense before it is matched. No AI model is called.

The run prints how many payments landed in each outcome, and how many
exceptions went to operations, compliance, or the MLRO.
"""

from __future__ import annotations

import sqlite3
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.capital_call import run_capital_call
from agents.cash_matcher import OUTCOMES, CashRunResult, process_statement
from ledger.db import connect
from ledger.exceptions import open_exceptions
from ledger.settings import TEST_FUNDS, record_cash_settings, record_test_fund_call_settings

USD = "Fictional Larkspur Test Fund I"
GBP = "Fictional Bramble Test Fund I"
PURPOSE = "Fictional portfolio investment"
GP = "Greer Testpartner"
STATEMENTS = ROOT / "data" / "test"

# Notice dates are ten business days before each due date.
CALLS = (
    (USD, 1, 20, "2026-03-02", "2026-03-16"),
    (USD, 2, 15, "2026-06-01", "2026-06-15"),
    (GBP, 1, 20, "2026-04-01", "2026-04-15"),
    (GBP, 2, 15, "2026-07-01", "2026-07-15"),
)


def run(conn: sqlite3.Connection) -> list[CashRunResult]:
    """Post the four calls, then process the USD and GBP statements."""
    record_test_fund_call_settings(conn)
    for fund_name, _currency in TEST_FUNDS:
        row = conn.execute(
            "SELECT id FROM entities WHERE name = ?",
            (fund_name,),
        ).fetchone()
        if row is None:
            raise RuntimeError(f"{fund_name} is not on the ledger.")
        record_cash_settings(conn, int(row["id"]), fund_name=fund_name)
    for fund_name, call_number, percent, notice_date, due_date in CALLS:
        if _call_already_posted(conn, fund_name, due_date):
            continue
        result = run_capital_call(
            conn,
            fund_name=fund_name,
            call_number=call_number,
            call_percent=percent,
            purpose=PURPOSE,
            due_date=due_date,
            notice_date=notice_date,
            gp_approver=GP,
        )
        if result.status != "posted":
            raise RuntimeError(
                f"{fund_name} call due {due_date} was not posted: {result.detail}"
            )
    return [
        process_statement(conn, STATEMENTS / "camt053_USD.xml"),
        process_statement(conn, STATEMENTS / "camt053_GBP.xml"),
    ]


def _call_already_posted(conn: sqlite3.Connection, fund_name: str, due_date: str) -> bool:
    """True when this fund already has a capital call due on that date.

    Posting the same call again would stack another receivable on top of the
    notice. A later bank receipt equal to the notice would then look short.
    """
    row = conn.execute(
        """
        SELECT COUNT(*) AS n
        FROM journal_entries
        JOIN entities ON entities.id = journal_entries.entity_id
        WHERE entities.name = ?
          AND journal_entries.description LIKE 'Capital call %'
          AND substr(journal_entries.description, -10) = ?
        """,
        (fund_name, due_date),
    ).fetchone()
    return int(row["n"]) > 0


def summary(conn: sqlite3.Connection, results: list[CashRunResult]) -> str:
    """Counts by outcome, then counts by exception type."""
    lines: list[str] = []
    totals: Counter[str] = Counter()
    for result in results:
        counts = Counter(item.outcome for item in result.outcomes)
        totals.update(counts)
        lines.append(f"{result.fund_name}: {len(result.outcomes)} payments")
        for name in OUTCOMES:
            lines.append(f"  {name}: {counts[name]}")
        extra = sorted(set(counts) - set(OUTCOMES))
        for name in extra:
            lines.append(f"  {name}: {counts[name]}")
        lines.append("")
    payment_count = sum(len(result.outcomes) for result in results)
    lines.append(f"All funds: {payment_count} payments")
    for name in OUTCOMES:
        lines.append(f"  {name}: {totals[name]}")
    lines.append("")
    lines.append("Exceptions")
    grouped: Counter[tuple[str, str]] = Counter()
    for row in open_exceptions(conn):
        grouped[(str(row["exception_type"]), str(row["owner"]))] += 1
    if not grouped:
        lines.append("  none")
    for (exception_type, owner), count in sorted(grouped.items()):
        lines.append(f"  {exception_type} to {owner}: {count}")
    return "\n".join(lines)


def main() -> None:
    conn = connect()
    try:
        print(summary(conn, run(conn)))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
