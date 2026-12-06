"""Shared prompt format and text normalisation.

Training (generate_dataset.py) and inference (server.py) must build the prompt
exactly the same way, so both import from here.
"""
from __future__ import annotations

import re
import unicodedata

# Kept deliberately short: every system-prompt token is prefilled on every request.
SYSTEM_PROMPT = "Romanized Nepali to Devanagari."

_WS_RE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([।॥?!,])")


def normalize_roman(text: str) -> str:
    """Canonical form of a Romanized Nepali input line (lowercase, single spaces)."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("…", "...")
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"')
    return _WS_RE.sub(" ", text).strip().lower()


def normalize_devanagari(text: str) -> str:
    """Canonical form of a Devanagari target sentence."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("…", "...")
    text = _WS_RE.sub(" ", text).strip()
    return _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)


def build_messages(roman: str, nepali: str | None = None) -> list[dict]:
    """Chat messages for one example. Pass `nepali` for training rows."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": roman},
    ]
    if nepali is not None:
        messages.append({"role": "assistant", "content": nepali})
    return messages
