"""Ask Gemini for the wording of a capital call notice.

One request covers the whole call. Gemini is told the fictional fund name
and the call purpose, and nothing else about the investors. The wording
uses placeholders and must not contain figures or dates. Other code fills
the placeholders afterwards.

If there is no API key, or Gemini does not return usable wording, a fixed
plain-English template is used instead. The model recorded for that path
is none.

This file does not read data/test/answer_key.csv.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from dotenv import load_dotenv

from agents.notice_types import NoticeWording

# Current free-tier Gemini Flash model. Override with GEMINI_MODEL in .env.
DEFAULT_MODEL = "gemini-3.8-flash"

PLACEHOLDERS = (
    "investor_name",
    "amount",
    "currency",
    "due_date",
    "payment_reference",
    "bank_details",
)

FALLBACK_TEMPLATE = (
    "Dear {investor_name},\n\n"
    "This letter is your capital call notice. "
    "Please pay {currency} {amount} by {due_date}. "
    "Quote payment reference {payment_reference} on your payment. "
    "Send the funds to {bank_details}.\n\n"
    "Yours sincerely,\n"
    "The General Partner\n"
)

_ROOT = Path(__file__).resolve().parent.parent
_DIGIT = re.compile(r"[0-9]")


def write_wording(fund_name: str, purpose: str) -> NoticeWording:
    """Return notice wording for this fund and purpose.

    Gemini is called only when GEMINI_API_KEY is set. Otherwise the fixed
    template is returned and the model is none.
    """
    load_dotenv(_ROOT / ".env")
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    model = os.environ.get("GEMINI_MODEL", "").strip() or DEFAULT_MODEL
    if not api_key:
        return NoticeWording(FALLBACK_TEMPLATE, "none", "no api key")
    if _DIGIT.search(fund_name) or _DIGIT.search(purpose):
        return NoticeWording(
            FALLBACK_TEMPLATE, "none", "fund name or purpose contains a number"
        )
    try:
        raw = _request_wording(api_key, model, fund_name, purpose)
    except Exception:
        return NoticeWording(FALLBACK_TEMPLATE, "none", "gemini request failed")
    cleaned = _clean_wording(raw)
    if not _usable(cleaned):
        return NoticeWording(FALLBACK_TEMPLATE, "none", "gemini wording rejected")
    return NoticeWording(cleaned, model, "gemini")


def build_prompt(fund_name: str, purpose: str) -> str:
    """The single request sent to Gemini.

    The only call facts in the text are the fund name and the purpose.
    """
    placeholder_list = ", ".join("{" + name + "}" for name in PLACEHOLDERS)
    return (
        "Write the wording of one capital call notice letter.\n"
        f"The fund name is: {fund_name}.\n"
        f"The purpose of the call is: {purpose}.\n"
        "Use these placeholders exactly and do not fill them in: "
        f"{placeholder_list}.\n"
        "The wording must not contain any figures or dates. "
        "Do not write any digits. "
        "Do not invent investors, amounts, dates, or bank details. "
        "Write plain English only, with no sample figures.\n"
    )


def _request_wording(api_key: str, model: str, fund_name: str, purpose: str) -> str:
    """One Gemini request. Tests replace this so they never call Gemini."""
    from google import genai

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=build_prompt(fund_name, purpose),
    )
    text = response.text
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("Gemini returned no wording.")
    return text


def _clean_wording(text: str) -> str:
    """Drop a surrounding code fence and extra blank edges."""
    stripped = text.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3:
            stripped = "\n".join(lines[1:-1]).strip()
    return stripped


def _usable(template: str) -> bool:
    """True when the wording has every placeholder and no digits or extra braces."""
    if not template or _DIGIT.search(template):
        return False
    remaining = template
    for name in PLACEHOLDERS:
        token = "{" + name + "}"
        if token not in remaining:
            return False
        remaining = remaining.replace(token, "")
    return "{" not in remaining and "}" not in remaining
