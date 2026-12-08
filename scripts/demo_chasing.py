"""Chase unpaid calls on the fictional test funds and print the result.

Cash is posted and the AI matcher has run first. For each fund and each
call, chasing runs as of that call's due date plus 1, 5, and 10 weekdays.
The third date is then run again to show a stage is not sent twice.

Gemini writes reminder wording only when GEMINI_API_KEY is set. With no
key, or if that call fails, the fixed template is used and the model is none.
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

from agents.call_checker import _weekdays_after
from agents.chaser_checker import money_from_cents
from agents.chasing import ChaseAction, run_chasing
from ledger.db import connect
from ledger.settings import TEST_FUNDS
from scripts.demo_ai_match import run as match_cash
from scripts.demo_cash import CALLS


def run(conn: sqlite3.Connection) -> None:
    """Post cash, match what can be matched, then chase each call."""
    match_cash(conn)
    print("Chasing unpaid capital calls")
    for fund_name, _currency in TEST_FUNDS:
        entity_id = _entity_id(conn, fund_name)
        fund_calls = [call for call in CALLS if call[0] == fund_name]
        for _fund, call_number, _percent, _notice, due_date in fund_calls:
            for weekdays in (1, 5, 10):
                as_of = _weekdays_after(date.fromisoformat(due_date), weekdays).isoformat()
                result = run_chasing(conn, entity_id, as_of)
                _print_day(fund_name, call_number, due_date, as_of, result.actions)
        print(f"Running the third date again for {fund_name}")
        for _fund, call_number, _percent, _notice, due_date in fund_calls:
            as_of = _weekdays_after(date.fromisoformat(due_date), 10).isoformat()
            before_letters = _count(conn, "SELECT COUNT(*) AS n FROM chasers")
            before_defaults = _count(
                conn,
                "SELECT COUNT(*) AS n FROM exceptions WHERE exception_type = 'potential_default'",
            )
            result = run_chasing(conn, entity_id, as_of)
            new_letters = _count(conn, "SELECT COUNT(*) AS n FROM chasers") - before_letters
            new_defaults = (
                _count(
                    conn,
                    "SELECT COUNT(*) AS n FROM exceptions WHERE exception_type = 'potential_default'",
                )
                - before_defaults
            )
            _print_day(fund_name, call_number, due_date, as_of, result.actions, again=True)
            print(f"  new letters stored: {new_letters}")
            print(f"  new potential_default rows: {new_defaults}")
    _print_sample(conn)


def _print_day(
    fund_name: str,
    call_number: int,
    due_date: str,
    as_of: str,
    actions: tuple[ChaseAction, ...],
    *,
    again: bool = False,
) -> None:
    label = "again " if again else ""
    print(
        f"{label}{fund_name} call {call_number} due {due_date} as of {as_of}"
    )
    chosen = [action for action in actions if action.due_date == due_date]
    counts: Counter[str] = Counter()
    for action in chosen:
        counts[action.stage] += 1
        flag = (
            "possible_unidentified_payment"
            if action.possible_unidentified_payment
            else "-"
        )
        stored = "yes" if action.letter_stored else "no"
        print(
            f"  {action.investor_id} {action.investor_name}  {action.call_reference}  "
            f"outstanding {money_from_cents(action.outstanding_cents)} {action.currency}  "
            f"weekdays {action.weekdays_overdue}  stage {action.stage}  "
            f"letter {stored}  model {action.model}  flags {flag}"
        )
    if not chosen:
        print("  no arrears for this call")
    count_text = ", ".join(f"{stage} {counts[stage]}" for stage in sorted(counts)) or "none"
    print(f"  counts: {count_text}")


def _print_sample(conn: sqlite3.Connection) -> None:
    row = conn.execute(
        """
        SELECT investor_id, call_reference, stage, ai_model, letter_text
        FROM chasers
        ORDER BY id
        LIMIT 1
        """
    ).fetchone()
    print("Sample letter")
    if row is None:
        print("No letter was stored.")
        return
    print(
        f"{row['investor_id']} {row['call_reference']} {row['stage']} model {row['ai_model']}"
    )
    print(row["letter_text"])


def _entity_id(conn: sqlite3.Connection, fund_name: str) -> int:
    row = conn.execute(
        "SELECT id FROM entities WHERE name = ?",
        (fund_name,),
    ).fetchone()
    if row is None:
        raise RuntimeError(f"{fund_name} is not on the ledger.")
    return int(row["id"])


def _count(conn: sqlite3.Connection, sql: str) -> int:
    return int(conn.execute(sql).fetchone()["n"])


def main() -> None:
    conn = connect()
    try:
        run(conn)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
