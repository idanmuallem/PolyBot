"""LLM evaluators. Same name and signature as BaseBrain._calculate_probability,
so a brain delegates to one directly. Skeleton: no LLM call yet.
"""

from typing import Protocol

from core.models import MarketData


class ProbabilityEvaluator(Protocol):
    def calculate_probability(self, market: MarketData, live_truth: float) -> float:
        """Raw probability in [0, 1] for *market*; BaseBrain.evaluate() anchors it."""


class NullEvaluator:
    """Defers to the market (zero edge); the default until a real evaluator is scored offline."""

    def calculate_probability(self, market: MarketData, live_truth: float) -> float:
        return market.implied_prob()
