from brains.llm_forecast import LLMForecastBrain
from core.models import MarketData


def _market():
    return MarketData(
        market_id="m", asset_type="Crypto::BTCUSDT", strike_price=100_000.0,
        question="Will BTC hit $100,000?", market_name="m", initial_price=0.5,
        volume=1000.0, best_bid=0.49, best_ask=0.51,
    )


def test_skeleton_brain_defers_to_market_and_is_not_tradable():
    signal = LLMForecastBrain().evaluate(_market(), live_truth=0.0)
    assert not signal.is_tradable
