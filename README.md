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
