"""Integration: entries are judged on the Executable price (YES costs the
best ask, NO costs one minus the YES best bid). Driven one engine tick at a
time (tests/tick_harness.py) with the real CryptoHunter on a FakeGamma that
serves bestBid/bestAsk, a FakeVenue and a real Ledger."""
from unittest.mock import patch

import pytest

from core.trading_config import TradingConfig
from hunters.crypto import CryptoHunter
from tests.tick_harness import FakeGamma, FakeSpotVol, gamma_event, make_tick_pipeline
from trading.fake_venue import FakeVenue
from trading.venue import MarketRef


def _config(**overrides):
    # entry_k=1.0: the patched brain probability is the fair value.
    values = dict(
        trading_mode="dry_run", min_ev=0.10, entry_k=1.0,
        daily_limit_usd=15.0, max_bet_size_usd=3.0, max_daily_trades=10,
        min_trading_balance=1.0, loop_delay_seconds=0.01,
    )
    values.update(overrides)
    return TradingConfig(**values)


def _pipeline(tmp_path, event):
    venue = FakeVenue(cash=1000.0)
    token = event["markets"][0]["clobTokenIds"].split('"')[1]
    venue.list_market(MarketRef(yes_token_id=token, no_token_id=f"{token}_no"),
                      event["markets"][0]["lastTradePrice"])
    hunter = CryptoHunter(http_get=FakeGamma([event]), data_client=FakeSpotVol({"BTCUSDT": 97_000.0}))
    pipeline, ctx, rows = make_tick_pipeline(tmp_path, paper=venue, config=_config(), hunters=[hunter])
    return pipeline, ctx, rows


async def _tick(pipeline, fair):
    with patch("brains.crypto.HybridCryptoBrain._calculate_probability", return_value=fair):
        await pipeline.tick()


def _btc(token, last, bid, ask):
    return gamma_event("Bitcoin above $95,000?", token, last, bid=bid, ask=ask)


@pytest.mark.asyncio
async def test_yes_entry_is_judged_and_recorded_at_the_best_ask(tmp_path):
    pipeline, ctx, rows = _pipeline(tmp_path, _btc("btc", last=0.50, bid=0.48, ask=0.53))

    await _tick(pipeline, fair=0.80)

    (holding,) = ctx.ledger.open_positions()
    assert holding.side == "YES"
    assert holding.entry_price == pytest.approx(0.53)
    assert holding.edge == pytest.approx(0.80 - 0.53)
    assert holding.entry_k == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_no_entry_is_judged_and_recorded_at_one_minus_the_best_bid(tmp_path):
    pipeline, ctx, rows = _pipeline(tmp_path, _btc("btc", last=0.50, bid=0.48, ask=0.53))

    await _tick(pipeline, fair=0.20)

    (holding,) = ctx.ledger.open_positions()
    assert holding.side == "NO"
    assert holding.entry_price == pytest.approx(0.52)
    assert holding.edge == pytest.approx(0.80 - 0.52)


@pytest.mark.asyncio
@pytest.mark.parametrize("bid, ask", [(None, 0.53), (0.48, None)])
async def test_a_market_missing_a_quote_is_skipped_with_a_logged_reason(tmp_path, capsys, bid, ask):
    pipeline, ctx, rows = _pipeline(tmp_path, _btc("btc", last=0.50, bid=bid, ask=ask))

    await _tick(pipeline, fair=0.80)

    assert ctx.ledger.open_positions() == []
    assert "'no_quote': 1" in capsys.readouterr().out
    assert [(token, p["reason"]) for level, token, p in rows if level == "FILTERED"] == [("btc", "no_quote")]


@pytest.mark.asyncio
async def test_a_no_entry_at_an_executable_price_of_075_is_allowed(tmp_path):
    # YES last 0.25 used to cut this NO entry off (NO capped at 0.70).
    pipeline, ctx, rows = _pipeline(tmp_path, _btc("btc", last=0.25, bid=0.25, ask=0.27))

    await _tick(pipeline, fair=0.10)

    (holding,) = ctx.ledger.open_positions()
    assert holding.side == "NO"
    assert holding.entry_price == pytest.approx(0.75)


@pytest.mark.asyncio
async def test_a_no_entry_at_an_executable_price_of_085_is_filtered(tmp_path):
    # YES (ask 0.31) is inside the bounds; the chosen NO side (0.85) is not.
    pipeline, ctx, rows = _pipeline(tmp_path, _btc("btc", last=0.16, bid=0.15, ask=0.31))

    await _tick(pipeline, fair=0.01)

    assert ctx.ledger.open_positions() == []
    (filtered,) = [p for level, _, p in rows if level == "FILTERED"]
    assert filtered["side"] == "NO"
    assert filtered["entry_price"] == pytest.approx(0.85)
