"""Ask Gemini which open capital call an unmatched payment belongs to.

The model sees the payment and the fund's open calls, and must answer with
JSON only. If there is no API key, the call fails, or the reply is not valid
JSON, there is no proposal and the model is none. This module does not post.

This file does not read data/test/answer_key.csv. The match proposer must
not read the answer key.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from agents.match_verifier import OpenCall, UnmatchedPayment

# Current free-tier Gemini Flash model. Override with GEMINI_MODEL in .env.
DEFAULT_MODEL = "gemini-3.8-flash"

_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class MatchProposal:
    """What the model returned, or an empty proposal when it was not used."""

    investor_id: str | None
    call_reference: str | None
    reason: str
    model: str

    @property
    def proposed(self) -> bool:
        """True when the model named an investor and a call reference."""
        return bool(self.investor_id and self.call_reference)


def propose_match(
    payment: UnmatchedPayment,
    open_calls: tuple[OpenCall, ...],
) -> MatchProposal:
    """One Gemini request for this payment. No key or a bad reply proposes nothing."""
    load_dotenv(_ROOT / ".env")
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    model = os.environ.get("GEMINI_MODEL", "").strip() or DEFAULT_MODEL
    if not api_key:
        return MatchProposal(None, None, "no api key", "none")
    try:
        raw = _request_proposal(api_key, model, build_prompt(payment, open_calls))
    except Exception:
        return MatchProposal(None, None, "gemini request failed", "none")
    parsed = _parse_proposal(raw)
    if parsed is None:
        return MatchProposal(None, None, "reply was not valid JSON", "none")
    return MatchProposal(
        investor_id=parsed[0],
        call_reference=parsed[1],
        reason=parsed[2],
        model=model,
    )


def build_prompt(payment: UnmatchedPayment, open_calls: tuple[OpenCall, ...]) -> str:
    """The single request sent to Gemini for this payment."""
    lines = [
        "Match this unmatched capital-call payment to one open call.",
        "Reply with JSON only and no other text.",
        'Use {"investor_id": "<id>", "call_reference": "<reference>", "reason": "<short reason>"}',
        'or {"investor_id": null} if you are not sure.',
        "Do not guess.",
        "",
        "Payment:",
        f"amount: {_money(payment.amount_cents)}",
        f"currency: {payment.currency}",
        f"value_date: {payment.value_date}",
        f"payer_name: {payment.payer_name}",
        f"payer_country: {payment.payer_country}",
        f"payer_bank: {payment.payer_bank_name}",
        f"payer_bank_country: {payment.payer_bank_country}",
        f"reference: {payment.reference}",
        "",
        "Open capital calls:",
    ]
    if not open_calls:
        lines.append("(none)")
    for call in open_calls:
        lines.append(
            "investor_id: {investor_id}; investor_name: {name}; "
            "call_reference: {reference}; amount_outstanding: {amount}; "
            "due_date: {due}; currency: {currency}".format(
                investor_id=call.investor_id,
                name=call.investor_name,
                reference=call.call_reference,
                amount=_money(call.outstanding_cents),
                due=call.due_date,
                currency=call.currency,
            )
        )
    return "\n".join(lines)


def _request_proposal(api_key: str, model: str, prompt: str) -> str:
    """One Gemini request. Tests replace this so they never call Gemini."""
    from google import genai

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(model=model, contents=prompt)
    text = response.text
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("Gemini returned no proposal.")
    return text


def _parse_proposal(text: str) -> tuple[str | None, str | None, str] | None:
    """Return investor id, call reference, and reason, or None when the JSON is invalid."""
    cleaned = text.strip()
    if cleaned.startswith("```") and cleaned.endswith("```"):
        parts = cleaned.splitlines()
        if len(parts) >= 3:
            cleaned = "\n".join(parts[1:-1]).strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or "investor_id" not in data:
        return None
    reason = data.get("reason", "")
    if reason is None:
        reason = ""
    if not isinstance(reason, str):
        return None
    investor = data.get("investor_id")
    if investor is None:
        return None, None, reason.strip()
    reference = data.get("call_reference")
    if not isinstance(investor, str) or not investor.strip():
        return None
    if not isinstance(reference, str) or not reference.strip():
        return None
    return investor.strip(), reference.strip(), reason.strip()


def _money(cents: int) -> str:
    return f"{cents // 100}.{cents % 100:02d}"
