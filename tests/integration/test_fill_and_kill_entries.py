"""Integration: Dry run and Live run enter the same way, fill-and-kill at the
Executable price (#90). One engine tick at a time (tests/tick_harness.py) on
a FakeVenue with a real Ledger: the Ledger holds only the shares that
filled, and the Account spends only on what filled."""
from unittest.mock import patch

import pytest

import store.writer as sw
from tests.integration.test_account_budget_tick import _btc_market, _config
from tests.tick_harness import FixedMarketScanner, live_fake, make_tick_pipeline
from trading.fake_venue import FakeVenue
from trading.venue import MarketRef


def _pipeline(tmp_path, mode, market, **config):
    """A pipeline trading on a paper or live FakeVenue that lists *market*."""
    venue = FakeVenue(cash=1000.0) if mode == "paper" else live_fake(cash=1000.0)
    venue.list_market(MarketRef.from_market(market), market.initial_price)
    config.setdefault("trading_mode", "dry_run" if mode == "paper" else "live_run")
    pipeline, ctx, rows = make_tick_pipeline(
        tmp_path, active=mode, config=_config(**config),
        scanner=FixedMarketScanner(market, live_truth=97_000.0),
        **{mode: venue},
    )
    if mode == "live":
        sw.write_live_trading_requested(ctx.db_path, True)
    return pipeline, ctx, rows, venue


async def _tick(pipeline):
    # A 0.70 fair value on a market asking 0.40 clears min_ev.
    with patch("brains.crypto.HybridCryptoBrain._calculate_probability", return_value=0.70):
        await pipeline.tick()


MODES = pytest.mark.parametrize("mode", ["paper", "live"])


@MODES
@pytest.mark.asyncio
async def test_a_full_fill_is_held_and_spent_in_full(tmp_path, mode):
    market = _btc_market()
    pipeline, ctx, _, _ = _pipeline(tmp_path, mode, market)

    await _tick(pipeline)

    [holding] = ctx.ledger.open_positions()
    assert (holding.token_id, holding.shares, holding.entry_price) == ("tok1", pytest.approx(7.5), 0.40)
    assert pipeline.account.snapshot().spent_today == pytest.approx(3.0)


@MODES
@pytest.mark.asyncio
async def test_a_partial_fill_is_held_and_spent_at_its_filled_size(tmp_path, mode):
    market = _btc_market()
    pipeline, ctx, rows, venue = _pipeline(tmp_path, mode, market)
    venue.limit_depth(MarketRef.from_market(market), "YES", 5.0)  # 5 of the 7.5 shares on offer

    await _tick(pipeline)

    [holding] = ctx.ledger.open_positions()
    assert holding.shares == pytest.approx(5.0)
    assert pipeline.account.snapshot().spent_today == pytest.approx(2.0)
    assert [p.shares for p in venue.open_positions()] == [pytest.approx(5.0)]
    assert "RECONCILE-DRIFT" not in [level for level, _, _ in rows]


@MODES
@pytest.mark.asyncio
async def test_a_fill_of_nothing_records_and_spends_nothing(tmp_path, mode):
    market = _btc_market()
    pipeline, ctx, rows, venue = _pipeline(tmp_path, mode, market)
    venue.set_price(MarketRef.from_market(market), "YES", 0.45)  # the ask moved past the limit

    await _tick(pipeline)

    assert ctx.ledger.open_positions() == []
    assert ctx.ledger.transactions() == []
    assert pipeline.account.snapshot().spent_today == 0.0
    assert venue.open_positions() == []
    assert "TRACK" not in [level for level, _, _ in rows]


@pytest.mark.asyncio
async def test_a_fill_of_nothing_uses_no_trade_slot(tmp_path):
    market = _btc_market()
    pipeline, ctx, _, venue = _pipeline(tmp_path, "paper", market, max_daily_trades=1)
    ref = MarketRef.from_market(market)
    venue.set_price(ref, "YES", 0.45)
    await _tick(pipeline)

    venue.set_price(ref, "YES", 0.40)
    await _tick(pipeline)

    assert [h.shares for h in ctx.ledger.open_positions()] == [pytest.approx(7.5)]
