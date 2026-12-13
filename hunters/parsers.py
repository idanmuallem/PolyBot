"""Strike value extraction from market text, one function per asset domain."""

import re
from typing import Optional


# ── Economy ──────────────────────────────────────────────────────────────────

_PCT     = re.compile(r"(\d{1,4}(?:\.\d{1,2})?)\s*(%|percent)")
_BPS     = re.compile(r"(\d{1,4})\s*bps?\b")
_DECIMAL = re.compile(r"(\d{1,3}(?:\.\d{1,2})?)(?=\s|$|(\+|\-|rate|percent|level))")


def extract_economy_strike(question: str, anchor_val: float) -> Optional[float]:
    """Return a strike embedded in *question* within ~5 units of *anchor_val*."""
    candidates = []
    for match in _PCT.finditer(question):
        try:
            candidates.append(float(match.group(1)))
        except Exception:
            pass
    for match in _BPS.finditer(question):
        try:
            candidates.append(float(match.group(1)) / 100.0)
        except Exception:
            pass
    for match in _DECIMAL.finditer(question):
        try:
            val = float(match.group(1))
            if val <= 100:
                candidates.append(val)
        except Exception:
            pass
    valid = [c for c in candidates if abs(c - anchor_val) < 5.0]
    return valid[0] if valid else None


# ── Crypto ───────────────────────────────────────────────────────────────────

_MONTHS = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
           r"|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
# "December 31, 2026", "Dec 31st", "March 3" - a date, never a strike
_DATE = re.compile(rf"\b{_MONTHS}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?\b(?:,?\s*(?:19|20)\d{{2}}\b)?", re.I)
_YEAR = re.compile(r"(?<![\d,.$])\b(?:19|20)\d{2}\b(?![\d,])")
_NUM = r"(\d[\d,]*(?:\.\d+)?)([kmb])?(?![A-Za-z0-9])"
_DOLLAR = re.compile(r"\$\s*" + _NUM, re.I)
_ARROW = re.compile(r"[↑↓]\s*\$?\s*" + _NUM, re.I)
_BARE = re.compile(r"(?<![\w$.,])" + _NUM, re.I)
_SUFFIX = {"k": 1e3, "m": 1e6, "b": 1e9}


def _values(pattern: "re.Pattern", text: str) -> list:
    out = []
    for m in pattern.finditer(text):
        try:
            val = float(m.group(1).replace(",", "").rstrip("."))
        except ValueError:
            continue
        out.append(val * _SUFFIX.get((m.group(2) or "").lower(), 1))
    return out


def extract_crypto_strike(text: str, anchor: float) -> Optional[float]:
    """Return the strike stated in crypto market text.

    Explicit prices win: `$`-prefixed amounts first, then the value after a
    ↑/↓ group marker, then bare numbers. Dates and years are removed first,
    `k`/`M`/`B` suffixes are expanded, and within a tier the candidate closest
    to *anchor* (within 0.05x-50x of it) is chosen.
    """
    if not text:
        return None

    dated = _DATE.sub(" ", text)
    tiers = (
        _values(_DOLLAR, dated),
        _values(_ARROW, dated),
        _values(_BARE, _YEAR.sub(" ", dated)),
    )
    for numbers in tiers:
        if anchor and anchor > 0:
            numbers = [n for n in numbers if 0.05 <= n / anchor <= 50.0]
        if numbers:
            if anchor and anchor > 0:
                return min(numbers, key=lambda x: abs(x - anchor))
            return max(numbers)

    print(f"[Parser] FAILED to extract strike from: {text}")
    return None
