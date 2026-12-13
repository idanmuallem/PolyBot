"""Integration: entries are gated by MIN_EV alone and record their `edge` and
`entry_k`; open positions are never exited for edge decay. Driven one engine
tick at a time (tests/tick_harness.py) on a FakeVenue with a real Ledger."""
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

from core.fees import FeeSchedule
from core.models import MarketData
from core.trading_config import TradingConfig
from tests.tick_harness import FixedMarketScanner, levels, make_tick_pipeline
from trading.fake_venue import FakeVenue
from trading.venue import MarketRef


def _config(**overrides):
    values = dict(
        trading_mode="dry_run", min_ev=0.10, entry_k=1.0,
        daily_limit_usd=15.0, max_bet_size_usd=3.0, max_daily_trades=10,
        min_trading_balance=1.0, loop_delay_seconds=0.01,
        take_profit_pct=0.20, stop_loss_pct=-0.50,
    )
    values.update(overrides)
    return TradingConfig(**values)


def _btc_market(token="tok1", price=0.30):
    expiry = (datetime.now(timezone.utc) + timedelta(days=10)).isoformat()
    return MarketData(
        market_id=token, asset_type="Crypto::BTCUSDT", strike_price=95_000.0,
        question=f"Will BTC exceed $95,000? ({token})", market_name=f"BTC market {token}",
        initial_price=price, best_bid=price, best_ask=price, volume=500_000.0, expiry_date=expiry, no_market_id=f"{token}_no",
        fee_schedule=FeeSchedule(0.0),
    )


async def _tick(pipeline, fair):
    with patch("brains.crypto.HybridCryptoBrain._calculate_probability", return_value=fair):
        await pipeline.tick()


def _track(rows):
    return next(payload for level, _, payload in rows if level == "TRACK")


@pytest.mark.asyncio
async def test_candidate_clearing_min_ev_enters_with_a_small_edge(tmp_path):
    # Brain 0.34 vs market 0.30 (entry_k=1: trust the brain): EV = 0.34/0.30 - 1
    # ~ 0.13 clears MIN_EV 0.10, while the edge is only 0.04.
    market = _btc_market(price=0.30)
    venue = FakeVenue(cash=1000.0)
    venue.list_market(MarketRef.from_market(market), market.initial_price)
    pipeline, ctx, rows = make_tick_pipeline(
        tmp_path, paper=venue, config=_config(),
        scanner=FixedMarketScanner(market, live_truth=97_000.0),
    )

    await _tick(pipeline, fair=0.34)

    assert "TRACK" in levels(rows)
    assert {h.token_id for h in ctx.ledger.open_positions()} == {"tok1"}


@pytest.mark.asyncio
async def test_entry_logs_and_records_entry_k_and_edge(tmp_path):
    market = _btc_market(price=0.30)
    venue = FakeVenue(cash=1000.0)
    venue.list_market(MarketRef.from_market(market), market.initial_price)
    pipeline, ctx, rows = make_tick_pipeline(
        tmp_path, paper=venue, config=_config(),
        scanner=FixedMarketScanner(market, live_truth=97_000.0),
    )

    await _tick(pipeline, fair=0.40)

    payload = _track(rows)
    assert payload["entry_k"] == pytest.approx(1.0)
    assert payload["edge"] == pytest.approx(0.10)
    assert not [key for key in payload if key.startswith("wang")]
    (holding,) = ctx.ledger.open_positions()
    assert holding.edge == pytest.approx(0.10)


@pytest.mark.asyncio
async def test_open_position_whose_edge_has_collapsed_is_held(tmp_path):
    # Entered at 0.55 with the brain at 0.55; the price has since risen to
    # 0.62 (+13%, inside take-profit and stop-loss). The old edge-decay exit
    # sold here; now only take-profit / stop-loss can close it.
    market = _btc_market(token="held", price=0.55)
    venue = FakeVenue(cash=1000.0)
    ref = MarketRef.from_market(market)
    venue.list_market(ref, 0.55)
    venue.buy(ref, "YES", 5.5)
    venue.set_price(ref, "YES", 0.6212)
    pipeline, ctx, rows = make_tick_pipeline(tmp_path, paper=venue, config=_config())
    ctx.ledger.record_entry(token_id="held", condition_id=None, side="YES", shares=10.0,
                            price=0.55, venue="paper", strategy="crypto",
                            pre_prob=0.55, post_prob=0.55, edge=0.0)

    await pipeline.tick()

    assert {h.token_id for h in ctx.ledger.open_positions()} == {"held"}
    assert not [level for level in levels(rows) if "DECAY" in level]
