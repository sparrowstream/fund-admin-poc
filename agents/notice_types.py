"""Records passed between the notice writer, the checker, and the workflow."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NoticeWording:
    """Letter wording for one call, before any investor figures are filled in.

    model is the Gemini model that wrote the wording, or none when the
    fixed template was used.
    """

    template: str
    model: str
    note: str = "wording"


@dataclass(frozen=True)
class NoticeCheck:
    """Whether every notice for one call may be released."""

    agrees: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class NoticeResult:
    """What the notice step did with one posted capital call."""

    status: str
    task_id: str
    model: str
    notice_paths: tuple[str, ...]
    proof_ids: tuple[int, ...]
    detail: str
    check: NoticeCheck | None
