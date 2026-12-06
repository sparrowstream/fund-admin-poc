"""Issue investor notices for one approved capital call on the USD test fund.

The call is the first USD call in the test data: 20 percent of commitment,
notice date 2026-03-02, due 2026-03-16. Payment references are taken from
calls.csv, which is the same reference the bank payments use.

Gemini writes the letter when GEMINI_API_KEY is set in .env. With no key,
or if Gemini fails, the fixed template is used. The checker still has to
agree before any notice is written.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.capital_call import run_capital_call
from agents.notices import issue_notices
from ledger.db import connect
from ledger.settings import record_test_fund_call_settings

USD_FUND = "Fictional Larkspur Test Fund I"
NOTICE_DATE = "2026-03-02"
DUE_DATE = "2026-03-16"
CALL_PERCENT = 20
PURPOSE = "Fictional portfolio investment"
GP = "Greer Testpartner"


def main() -> None:
    conn = connect()
    try:
        record_test_fund_call_settings(conn)
        call = run_capital_call(
            conn,
            fund_name=USD_FUND,
            call_number=1,
            call_percent=CALL_PERCENT,
            purpose=PURPOSE,
            due_date=DUE_DATE,
            notice_date=NOTICE_DATE,
            gp_approver=GP,
        )
        print(f"Capital call {call.status}: {call.detail}")
        if call.status != "posted":
            return
        result = issue_notices(conn, call)
        print(f"Notices {result.status}: {result.detail}")
        print(f"Model: {result.model}")
        print(f"Released {len(result.notice_paths)} notices")
        if result.notice_paths:
            print(f"First notice: {result.notice_paths[0]}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
