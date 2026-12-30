"""Brain backed by an llm evaluator.

As a BaseBrain its output goes through evaluate() and then the same Gate as
every other brain.
"""

from brains.base import BaseBrain
from core.models import MarketData
from llm import NullEvaluator, ProbabilityEvaluator


class LLMForecastBrain(BaseBrain):
    def __init__(self, evaluator: ProbabilityEvaluator | None = None):
        self.evaluator = evaluator or NullEvaluator()

    def _calculate_probability(self, market: MarketData, live_truth: float) -> float:
        return self.evaluator.calculate_probability(market, live_truth)
