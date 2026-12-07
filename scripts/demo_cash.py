"""Post both calls for both test funds and apply both bank statements.

The calls are approved by a named GP. Each bank receipt is posted to cash
suspense before it is matched. No AI model is called.

The run prints how many payments landed in each outcome, and how many
exceptions went to operations, compliance, or the MLRO. It then lists the
cash still in suspense for each fund, with the total and PASS or FAIL.
"""

from __future__ import annotations

import sqlite3
import sys
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.capital_call import run_capital_call
from agents.cash_matcher import OUTCOMES, CashRunResult, process_statement
from agents.suspense_check import HELD_PENDING, SuspenseItem, suspense_check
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
    # The notice ends with the due date, or with the due date and ", call N".
    marker = f", due {due_date}"
    row = conn.execute(
        """
        SELECT COUNT(*) AS n
        FROM journal_entries
        JOIN entities ON entities.id = journal_entries.entity_id
        WHERE entities.name = ?
          AND journal_entries.description LIKE 'Capital call %'
          AND instr(journal_entries.description, ?) > 0
        """,
        (fund_name, marker),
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


def suspense_summary(
    conn: sqlite3.Connection,
    results: list[CashRunResult],
    as_of: str,
) -> str:
    """One block per fund: each open suspense item, then the total and PASS or FAIL."""
    lines = [f"Suspense as of {as_of}"]
    for result in results:
        check = suspense_check(conn, result.entity_id, as_of)
        lines.append(result.fund_name)
        for item in check.items:
            lines.append(_item_line(item))
        status = "PASS" if check.passed else "FAIL"
        lines.append(f"  total {_money(check.total_cents)} {result.currency} {status}")
    return "\n".join(lines)


def _review_date(conn: sqlite3.Connection) -> str:
    """A date on or after every journal entry, so the check sees the whole book."""
    row = conn.execute("SELECT MAX(entry_date) AS entry_date FROM journal_entries").fetchone()
    latest = str(row["entry_date"]) if row is not None and row["entry_date"] else "2026-12-07"
    today = date.today().isoformat()
    if today >= latest:
        return today
    return latest


def _item_line(item: SuspenseItem) -> str:
    reference = item.payment_ref if item.payment_ref else "-"
    investor = item.investor_id if item.investor_id else "-"
    owner = item.owner if item.owner else "-"
    reason = item.reason
    if item.exception_type and item.reason == HELD_PENDING:
        reason = f"{item.reason} ({item.exception_type})"
    return (
        f"  {reference}  {investor}  {_money(item.amount_cents)} {item.currency}  "
        f"{item.value_date}  age {item.age_days}  {reason}  {owner}"
    )


def _money(cents: int) -> str:
    sign = "-" if cents < 0 else ""
    amount = abs(cents)
    return f"{sign}{amount // 100}.{amount % 100:02d}"


def main() -> None:
    conn = connect()
    try:
        results = run(conn)
        print(summary(conn, results))
        print()
        print(suspense_summary(conn, results, _review_date(conn)))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
