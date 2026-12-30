"""Offline eval harness for the LLM brain. Skeleton.

Input: JSONL, one resolved market per line (a MarketData dict plus "outcome": 0|1).
Output: Brier score of the brain's raw probability vs. the market's implied one.
Nothing here touches the Executor or any Venue.

    python scripts/eval_llm.py cases.jsonl
"""

import json
import sys

from brains.llm_forecast import LLMForecastBrain
from core.models import MarketData


def brier(pairs):
    return sum((p - y) ** 2 for p, y in pairs) / len(pairs) if pairs else float("nan")


def run(path: str) -> dict:
    brain = LLMForecastBrain()
    model, market = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            outcome = row.pop("outcome")
            m = MarketData(**row)
            model.append((brain.get_raw_probability(m, live_truth=0.0), outcome))
            market.append((m.implied_prob(), outcome))
    return {"n": len(model), "brier_model": brier(model), "brier_market": brier(market)}


if __name__ == "__main__":
    print(run(sys.argv[1]))
