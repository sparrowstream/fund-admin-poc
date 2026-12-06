"""The capital-call proposal and the checker's report.

These are the records the maker and the checker pass between them.
The amount maths lives in each agent, not here.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class InvestorAmount:
    """One investor's share of a proposed call, in whole cents."""

    investor_id: str
    investor_name: str
    commitment_cents: int
    amount_cents: int


@dataclass(frozen=True)
class CallProposal:
    """What the maker wants to call, or a refusal with the reasons."""

    fund_name: str
    entity_id: int | None
    currency: str
    call_percent: int
    purpose: str
    notice_date: str
    due_date: str
    call_total_cents: int
    investors_path: str
    lines: tuple[InvestorAmount, ...]
    accepted: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class CheckReport:
    """Whether the checker agrees with a proposal, and why."""

    agrees: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class CapitalCallResult:
    """What the workflow did with one capital call."""

    status: str
    task_id: str
    proposal: CallProposal
    check: CheckReport | None
    entry_ids: tuple[int, ...]
    proof_ids: tuple[int, ...]
    detail: str
