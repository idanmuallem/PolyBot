"""LLM parsers. Same method names and signatures the hunter and brain already call,
so a parser drops in where hunters/parsers.py and classify_resolution_type are used.
Skeleton: no LLM call yet.
"""

from typing import Optional, Protocol


class MarketParser(Protocol):
    def extract_strike(self, text: str, anchor: float) -> Optional[float]:
        """Mirrors BasePolymarketHunter.extract_strike."""

    def classify_resolution_type(self, description: str) -> str:
        """Mirrors brains.crypto.classify_resolution_type: "touch" or "unknown"."""


class NullParser:
    """Finds nothing; the default until a real parser is scored offline."""

    def extract_strike(self, text: str, anchor: float) -> Optional[float]:
        return None

    def classify_resolution_type(self, description: str) -> str:
        return "unknown"
