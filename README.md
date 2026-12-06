# Fund administration proof of concept

This is a proof of concept for running capital calls on closed-ended funds. The funds, investors, and amounts are made up. Do not put real client, investor, or fund data in this project.

Agents do the work. They prepare a capital call, check it, and record what they did. Those records go into an append-only ledger: new entries are added, and old entries are not changed or deleted.

## Folders

- `ledger` — the append-only record of what happened
- `agents` — the agents that carry out the capital-call work
- `rules` — the checks the agents follow
- `data` — made-up fund and investor data only
- `app` — the Streamlit app
- `tests` — tests

## Setup

```
pip install -r requirements.txt
```

## Test data

`python scripts/make_test_data.py` rebuilds the made-up investors, capital calls, and bank statements in `data/test/`. It uses a fixed random seed, so the files stay the same every time. The run adds two fund entities to the ledger, one in USD and one in GBP. It does not post investors, calls, or payments.

`data/test/answer_key.csv` is for tests and scoring only. Agents must not read it.
