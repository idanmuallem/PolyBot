"""Integration: Hunter → Brain pipeline with mocked external APIs."""
import json
from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock

from freezegun import freeze_time

from brains.crypto import HybridCryptoBrain
from core.models import MarketData
from core.trading_config import TradingConfig
from hunters.crypto import CryptoHunter
from tests.tick_harness import FakeGamma, FakeSpotVol


def _gamma_event(title="Bitcoin Price Market", price=0.55, volume=500_000,
                 question="Will BTC exceed $95000?", market_id="tok1", no_id="tok2"):
    return {
        "title": title,
        "slug": "bitcoin-price-market",
        "markets": [
            {
                "closed": False,
                "clobTokenIds": json.dumps([market_id, no_id]),
                "lastTradePrice": price,
                "bestBid": price,
                "bestAsk": price,
                "volume": volume,
                "question": question,
                "groupItemTitle": "Yes",
            }
        ],
    }


# ── Hunt returns valid MarketData ─────────────────────────────────────────────

def _hunter(spot, *events):
    return CryptoHunter(
        symbols=["BTCUSDT"], http_get=FakeGamma(events), data_client=FakeSpotVol({"BTCUSDT": spot}),
    )


def test_hunt_returns_marketdata_with_valid_fields():
    event = _gamma_event(question="Will BTC exceed $95000?", price=0.55, volume=500_000)

    [result] = _hunter(95_000.0, event).hunt()

    assert result.market_id == "tok1"
    assert result.strike_price == 95_000.0
    assert result.initial_price == 0.55
    assert result.volume == 500_000.0
    assert result.asset_type == "Crypto::BTCUSDT"


# ── Hunt result feeds brain evaluate ─────────────────────────────────────────

@freeze_time("2026-06-02T00:00:00+00:00")
def test_hunt_result_feeds_brain_evaluate():
    expiry = (datetime(2026, 6, 2, tzinfo=timezone.utc) + timedelta(days=10)).isoformat()
    event = _gamma_event(question="Will BTC exceed $95000?", price=0.55, volume=500_000)
    hunter = _hunter(97_000.0, event)
    [market] = hunter.hunt()
    # Override expiry to a known date for deterministic brain output
    market.expiry_date = expiry

    brain = HybridCryptoBrain()
    signal = brain.evaluate(market, hunter.get_live_truth(market), min_ev=0.01)

    assert 0.0 <= signal.post_prob <= 1.0
    assert isinstance(signal.expected_value, float)


# ── Asset matching ───────────────────────────────────────────────────────────

def test_a_market_on_an_asset_the_hunter_does_not_trade_is_not_found():
    # A BTC-only hunter does not price an ETH market
    event = _gamma_event(title="Ethereum Price Market", question="Will ETH exceed $5000?",
                         price=0.50, volume=500_000)
    event["slug"] = "ethereum-price-market"

    assert _hunter(95_000.0, event).hunt() == []


# ── Scanner TTE filters ───────────────────────────────────────────────────────

@freeze_time("2026-06-02T00:00:00+00:00")
def test_scanner_rejects_market_with_tte_too_short():
    from hunters.scanner import PolymarketScannerHunter
    from core.bridge import DataBridge

    bridge = DataBridge()
    bridge.current_balance = 100.0
    config = TradingConfig(trading_mode="dry_run", min_tte_minutes=60, max_tte_days=180)
    executor = MagicMock()

    # Market expires in 10 minutes
    expiry = (datetime(2026, 6, 2, tzinfo=timezone.utc) + timedelta(minutes=10)).isoformat()
    short_market = MarketData(
        market_id="tok_short", asset_type="Crypto::BTCUSDT",
        strike_price=95_000.0, question="Will BTC exceed $95000?",
        market_name="BTC Short", initial_price=0.50, best_bid=0.50, best_ask=0.50, volume=500_000.0,
        expiry_date=expiry,
    )

    mock_hunter = MagicMock()
    mock_hunter.hunt.return_value = [short_market]

    scanner = PolymarketScannerHunter(
        bridge=bridge, executor=executor, config=config, hunters=[mock_hunter]
    )
    log_calls = []
    found = scanner.get_active_markets(lambda level, *a, **kw: log_calls.append(level))

    assert found == []
    assert "FILTERED" in log_calls


@freeze_time("2026-06-02T00:00:00+00:00")
def test_scanner_rejects_market_with_tte_too_long():
    from hunters.scanner import PolymarketScannerHunter
    from core.bridge import DataBridge

    bridge = DataBridge()
    config = TradingConfig(trading_mode="dry_run", min_tte_minutes=60, max_tte_days=180)
    executor = MagicMock()

    # Market expires in 365 days (> max_tte_days=180)
    expiry = (datetime(2026, 6, 2, tzinfo=timezone.utc) + timedelta(days=365)).isoformat()
    far_market = MarketData(
        market_id="tok_far", asset_type="Crypto::BTCUSDT",
        strike_price=95_000.0, question="Will BTC exceed $95000?",
        market_name="BTC Far", initial_price=0.50, best_bid=0.50, best_ask=0.50, volume=500_000.0,
        expiry_date=expiry,
    )

    mock_hunter = MagicMock()
    mock_hunter.hunt.return_value = [far_market]

    scanner = PolymarketScannerHunter(
        bridge=bridge, executor=executor, config=config, hunters=[mock_hunter]
    )
    log_calls = []
    found = scanner.get_active_markets(lambda level, *a, **kw: log_calls.append(level))

    assert found == []
    assert "FILTERED" in log_calls
