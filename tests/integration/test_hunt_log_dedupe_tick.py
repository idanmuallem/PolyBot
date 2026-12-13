"""Integration: per-market skip rows (FILTERED, SCAN-SKIP, REJECTED) reach
hunt_history once per (status, reason), not once per tick. Driven one engine
tick at a time (tests/tick_harness.py) with the real CryptoHunter on a
FakeGamma, a FakeVenue and a real Ledger."""
from unittest.mock import patch

import pytest

from core.trading_config import TradingConfig
from hunters.crypto import CryptoHunter
from tests.tick_harness import FakeGamma, FakeSpotVol, gamma_event, make_tick_pipeline
from trading.fake_venue import FakeVenue
from trading.venue import MarketRef


def _btc(bid=0.48, ask=0.53):
    return gamma_event("Bitcoin above $95,000?", "btc", 0.50, bid=bid, ask=ask)


def _pipeline(tmp_path, gamma):
    venue = FakeVenue(cash=1000.0)
    venue.list_market(MarketRef(yes_token_id="btc", no_token_id="btc_no"), 0.50)
    config = TradingConfig(
        trading_mode="dry_run", min_ev=0.10, entry_k=1.0,
        daily_limit_usd=15.0, max_bet_size_usd=3.0, max_daily_trades=10,
        min_trading_balance=1.0, loop_delay_seconds=0.01,
    )
    hunter = CryptoHunter(http_get=gamma, data_client=FakeSpotVol({"BTCUSDT": 97_000.0}))
    return make_tick_pipeline(tmp_path, paper=venue, config=config, hunters=[hunter])


async def _tick(pipeline, fair):
    with patch("brains.crypto.HybridCryptoBrain._calculate_probability", return_value=fair):
        await pipeline.tick()


def _skip_rows(rows):
    return [(level, p.get("reason")) for level, token, p in rows
            if level in ("FILTERED", "SCAN-SKIP", "REJECTED") and token == "btc"]


@pytest.mark.asyncio
async def test_the_same_rejection_on_three_ticks_is_logged_once(tmp_path):
    pipeline, ctx, rows = _pipeline(tmp_path, FakeGamma([_btc()]))

    for _ in range(3):
        await _tick(pipeline, fair=0.55)  # EV below MIN_EV every tick

    assert _skip_rows(rows) == [("REJECTED", "EV below dynamic threshold")]


@pytest.mark.asyncio
async def test_a_changed_reason_is_logged_again(tmp_path):
    gamma = FakeGamma([_btc()])
    pipeline, ctx, rows = _pipeline(tmp_path, gamma)

    await _tick(pipeline, fair=0.55)
    gamma.events = [_btc(bid=None)]
    await _tick(pipeline, fair=0.55)
    await _tick(pipeline, fair=0.55)
    gamma.events = [_btc()]
    await _tick(pipeline, fair=0.55)

    assert _skip_rows(rows) == [
        ("REJECTED", "EV below dynamic threshold"),
        ("FILTERED", "no_quote"),
        ("REJECTED", "EV below dynamic threshold"),
    ]


@pytest.mark.asyncio
async def test_a_market_that_drops_out_is_logged_again_when_it_returns(tmp_path):
    gamma = FakeGamma([_btc()])
    pipeline, ctx, rows = _pipeline(tmp_path, gamma)

    await _tick(pipeline, fair=0.55)
    gamma.events = []
    await _tick(pipeline, fair=0.55)
    gamma.events = [_btc()]
    await _tick(pipeline, fair=0.55)

    assert _skip_rows(rows) == [("REJECTED", "EV below dynamic threshold")] * 2


@pytest.mark.asyncio
async def test_tracking_rows_are_always_written(tmp_path):
    pipeline, ctx, rows = _pipeline(tmp_path, FakeGamma([_btc()]))

    await _tick(pipeline, fair=0.80)
    await _tick(pipeline, fair=0.80)

    assert [level for level, _, _ in rows].count("TRACK") == 1
    assert _skip_rows(rows) == [("SCAN-SKIP", "already_owned_in_portfolio")]
