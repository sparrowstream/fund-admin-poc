"""Ask the matcher to clear unmatched cash, then print the suspense check.

Cash is posted by the cash demo first. Gemini proposes a match only when
GEMINI_API_KEY is set. Plain code verifies the proposal before anything is
applied. With no key, each unmatched payment stays in suspense.

No payment is applied twice.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.ai_matcher import MatchAttempt, run_ai_matching
from agents.suspense_check import suspense_check
from ledger.db import connect
from ledger.settings import TEST_FUNDS
from scripts.demo_cash import _item_line, _money, _review_date, run as post_cash


def run(conn: sqlite3.Connection) -> dict[str, tuple[MatchAttempt, ...]]:
    """Post the test cash, then match unmatched payments for each test fund."""
    post_cash(conn)
    attempts: dict[str, tuple[MatchAttempt, ...]] = {}
    for fund_name, _currency in TEST_FUNDS:
        row = conn.execute(
            "SELECT id FROM entities WHERE name = ?",
            (fund_name,),
        ).fetchone()
        if row is None:
            raise RuntimeError(f"{fund_name} is not on the ledger.")
        attempts[fund_name] = run_ai_matching(conn, int(row["id"]))
    return attempts


def report(conn: sqlite3.Connection, attempts: dict[str, tuple[MatchAttempt, ...]]) -> str:
    """One line per unmatched payment, then the suspense check for that fund."""
    as_of = _review_date(conn)
    lines = [f"AI match as of {as_of}"]
    for fund_name, _currency in TEST_FUNDS:
        fund_attempts = attempts.get(fund_name, ())
        row = conn.execute(
            "SELECT id, base_currency FROM entities WHERE name = ?",
            (fund_name,),
        ).fetchone()
        if row is None:
            continue
        lines.append(fund_name)
        if not fund_attempts:
            lines.append("  (no unmatched payments)")
        for attempt in fund_attempts:
            lines.append(_attempt_line(attempt))
        check = suspense_check(conn, int(row["id"]), as_of)
        for item in check.items:
            lines.append(_item_line(item))
        status = "PASS" if check.passed else "FAIL"
        lines.append(f"  total {_money(check.total_cents)} {row['base_currency']} {status}")
    return "\n".join(lines)


def _attempt_line(attempt: MatchAttempt) -> str:
    investor = attempt.investor_id if attempt.investor_id else "-"
    reference = attempt.call_reference if attempt.call_reference else "-"
    return (
        f"  {attempt.entry_ref}  {investor}  {reference}  "
        f"verified {_yes(attempt.verified)}  applied {_yes(attempt.applied)}  "
        f"held {_yes(attempt.held)}  late {_yes(attempt.late)}  {attempt.model}"
    )


def _yes(flag: bool) -> str:
    if flag:
        return "yes"
    return "no"


def main() -> None:
    conn = connect()
    try:
        print(report(conn, run(conn)))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
