"""Ask Gemini for the wording of a chaser letter.

One request covers one reminder stage for one fund. Gemini is told the
fictional fund name and the stage, and nothing about an investor. The
wording uses placeholders and must not contain figures or dates. Other
code fills the placeholders afterwards.

If there is no API key, or Gemini does not return usable wording, a fixed
plain-English template is used instead. The model recorded for that path
is none.

This file does not read data/test/answer_key.csv. The chaser writer must
not read the answer key.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from dotenv import load_dotenv

from agents.chaser_checker import BANNED_WORDS, INTERNAL_STAGE, PLACEHOLDERS

# Current free-tier Gemini Flash model. Override with GEMINI_MODEL in .env.
DEFAULT_MODEL = "gemini-3.8-flash"

_FALLBACK = {
    "first_reminder": (
        "Dear {investor_name},\n\n"
        "This is a reminder from {fund_name} about capital call {call_reference}, "
        "which was due on {due_date}.\n\n"
        "The amount called is {currency} {amount_called}. "
        "The amount received is {currency} {amount_paid}. "
        "The amount still outstanding is {currency} {outstanding}.\n\n"
        "Please send the amount still outstanding to {receiving_account}.\n\n"
        "Yours faithfully,\n"
        "The General Partner\n"
    ),
    "second_reminder": (
        "Dear {investor_name},\n\n"
        "This is a further reminder from {fund_name} about capital call {call_reference}, "
        "which was due on {due_date}.\n\n"
        "The amount called is {currency} {amount_called}. "
        "The amount received is {currency} {amount_paid}. "
        "The amount still outstanding is {currency} {outstanding}.\n\n"
        "Please send the amount still outstanding to {receiving_account}.\n\n"
        "Yours faithfully,\n"
        "The General Partner\n"
    ),
}

_STAGE_WORDS = {
    "first_reminder": "a first reminder that a capital call is unpaid",
    "second_reminder": "a further reminder that a capital call is still unpaid",
}

_ROOT = Path(__file__).resolve().parent.parent
_DIGIT = re.compile(r"[0-9]")
_BANNED = re.compile(r"\b(" + "|".join(BANNED_WORDS) + r")\b", re.IGNORECASE)


class ChaserWording:
    """Letter wording for one stage, before any investor figures are filled in.

    model is the Gemini model that wrote the wording, or none when the
    fixed template was used.
    """

    def __init__(self, template: str, model: str, note: str = "wording") -> None:
        self.template = template
        self.model = model
        self.note = note


def write_chaser_wording(fund_name: str, stage: str) -> ChaserWording:
    """Return chaser wording for this fund and stage.

    Gemini is called only when GEMINI_API_KEY is set. Otherwise the fixed
    template is returned and the model is none.
    """
    if stage not in _FALLBACK:
        raise ValueError(f"stage must be a reminder stage, not {stage}.")
    load_dotenv(_ROOT / ".env")
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    model = os.environ.get("GEMINI_MODEL", "").strip() or DEFAULT_MODEL
    if not api_key:
        return ChaserWording(_FALLBACK[stage], "none", "no api key")
    if _DIGIT.search(fund_name) or _DIGIT.search(stage):
        return ChaserWording(_FALLBACK[stage], "none", "fund name or stage contains a number")
    try:
        raw = _request_wording(api_key, model, fund_name, stage)
    except Exception:
        return ChaserWording(_FALLBACK[stage], "none", "gemini request failed")
    cleaned = _clean_wording(raw)
    if not _usable(cleaned):
        return ChaserWording(_FALLBACK[stage], "none", "gemini wording rejected")
    return ChaserWording(cleaned, model, "gemini")


def build_prompt(fund_name: str, stage: str) -> str:
    """The single request sent to Gemini for one stage.

    The only facts in the text are the fund name and the kind of reminder.
    """
    placeholder_list = ", ".join("{" + name + "}" for name in PLACEHOLDERS)
    banned = ", ".join(BANNED_WORDS)
    return (
        "Write the wording of one polite factual reminder letter about an unpaid capital call.\n"
        f"The fund name is: {fund_name}.\n"
        f"The letter is {_STAGE_WORDS[stage]}.\n"
        "Use these placeholders exactly and do not fill them in: "
        f"{placeholder_list}.\n"
        "The wording must not contain any figures or dates. "
        "Do not write any digits. "
        f"Do not use any of these words: {banned}. "
        "Do not mention the internal stage do_not_chase_payment_held. "
        "Do not invent investors, amounts, dates, or bank details. "
        "Write plain English only, with no sample figures.\n"
    )


def _request_wording(api_key: str, model: str, fund_name: str, stage: str) -> str:
    """One Gemini request. Tests replace this so they never call Gemini."""
    from google import genai

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=build_prompt(fund_name, stage),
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
    """True when the wording has every placeholder and no digits, banned words, or extra braces."""
    if not template or _DIGIT.search(template) or _BANNED.search(template):
        return False
    if INTERNAL_STAGE in template.casefold():
        return False
    remaining = template
    for name in PLACEHOLDERS:
        token = "{" + name + "}"
        if token not in remaining:
            return False
        remaining = remaining.replace(token, "")
    return "{" not in remaining and "}" not in remaining
