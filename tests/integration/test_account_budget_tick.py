"""Integration: the Account's budget (spend limits, one trade counter, the
daily reset) applies to model entries, driven one
engine tick at a time (tests/tick_harness.py) on a FakeVenue with a real
Ledger. The rules themselves are covered at the Account seam in
tests/unit/test_account_budget.py."""
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

from core.fees import FeeSchedule
from core.models import MarketData
from core.trading_config import TradingConfig
from tests.tick_harness import FixedMarketScanner, make_tick_pipeline
from trading.fake_venue import FakeVenue
from trading.venue import MarketRef


def _config(**overrides):
    # entry_k=1.0: the brain's probability is the fair value, so the fair
    # values the tests patch in are the ones EV is judged on.
    values = dict(
        trading_mode="dry_run", min_ev=0.30, entry_k=1.0,
        daily_limit_usd=15.0, max_bet_size_usd=3.0, max_daily_trades=10,
        min_trading_balance=1.0, loop_delay_seconds=0.01,
    )
    values.update(overrides)
    config = TradingConfig(**values)
    return config


def _btc_market(token="tok1", price=0.40, fee_rate=0.0):
    expiry = (datetime.now(timezone.utc) + timedelta(days=10)).isoformat()
    return MarketData(
        market_id=token, asset_type="Crypto::BTCUSDT", strike_price=95_000.0,
        question=f"Will BTC exceed $95,000? ({token})", market_name=f"BTC market {token}",
        initial_price=price, best_bid=price, best_ask=price, volume=500_000.0, expiry_date=expiry, no_market_id=f"{token}_no",
        fee_schedule=FeeSchedule(fee_rate),
    )


def _pipeline(tmp_path, config, markets=(), clock=None, cash=1000.0):
    venue = FakeVenue(cash=cash)
    for market in markets:
        venue.list_market(MarketRef.from_market(market), market.initial_price)
    scanner = FixedMarketScanner(markets[0], live_truth=97_000.0) if markets else None
    pipeline, ctx, rows = make_tick_pipeline(
        tmp_path, paper=venue, config=config, scanner=scanner, clock=clock,
    )
    return pipeline, ctx, rows, venue


async def _tick(pipeline, fair=0.70):
    # By default the brain sees a 0.70 fair value for a market priced 0.40:
    # EV clears min_ev.
    with patch("brains.crypto.HybridCryptoBrain._calculate_probability", return_value=fair):
        await pipeline.tick()


def _rejections(rows):
    return [payload.get("reason") for level, _, payload in rows
            if level == "REJECTED" and isinstance(payload, dict)]


@pytest.mark.asyncio
async def test_a_model_fill_is_spent_against_the_account(tmp_path):
    pipeline, ctx, rows, venue = _pipeline(tmp_path, _config(), markets=[_btc_market()])

    await _tick(pipeline)

    assert "TRACK" in [level for level, _, _ in rows]
    assert pipeline.account.snapshot().spent_today == pytest.approx(3.0)   # capped at max bet
    assert ctx.bridge.spent_today == pytest.approx(3.0)
    assert ctx.bridge.current_balance == pytest.approx(venue.cash())


@pytest.mark.asyncio
async def test_two_entries_of_different_edge_each_spend_the_stake(tmp_path):
    # A $50 stake, large enough that an edge-scaled size would differ
    # between a strong edge (0.95 fair) and a thin one (0.46 fair at 0.40).
    config = _config(max_bet_size_usd=50.0, daily_limit_usd=500.0, min_ev=0.10)
    pipeline, ctx, rows, venue = _pipeline(tmp_path, config, markets=[_btc_market("tok1")])
    await _tick(pipeline, fair=0.95)
    pipeline.hunter.market = _btc_market("tok2")
    venue.list_market(MarketRef.from_market(pipeline.hunter.market), 0.40)

    await _tick(pipeline, fair=0.46)

    assert [spent for _, _, _, spent in venue.fills] == pytest.approx([50.0, 50.0])
    assert ctx.bridge.spent_today == pytest.approx(100.0)


@pytest.mark.asyncio
async def test_an_entry_spends_what_remains_of_the_budget_below_the_stake(tmp_path):
    pipeline, ctx, rows, venue = _pipeline(
        tmp_path, _config(daily_limit_usd=5.0), markets=[_btc_market("tok1")],
    )
    for token in ("tok2", "tok3"):
        await _tick(pipeline)
        pipeline.hunter.market = _btc_market(token)
        venue.list_market(MarketRef.from_market(pipeline.hunter.market), 0.40)
    await _tick(pipeline)

    assert [spent for _, _, _, spent in venue.fills] == pytest.approx([3.0, 2.0])
    assert _rejections(rows) == ["daily_limit_reached"]


@pytest.mark.asyncio
async def test_the_daily_trade_count_refuses_entries_until_the_next_utc_day(tmp_path):
    now = {"t": datetime(2026, 10, 21, 23, 30, tzinfo=timezone.utc)}
    pipeline, ctx, rows, venue = _pipeline(
        tmp_path, _config(max_daily_trades=1, daily_limit_usd=100.0),
        markets=[_btc_market("tok1")], clock=lambda: now["t"],
    )
    await _tick(pipeline)
    pipeline.hunter.market = _btc_market("tok2")
    venue.list_market(MarketRef.from_market(pipeline.hunter.market), 0.40)

    await _tick(pipeline)
    assert "daily_trade_limit_would_be_exceeded" in _rejections(rows)
    assert {h.token_id for h in ctx.ledger.open_positions()} == {"tok1"}

    now["t"] = datetime(2026, 10, 22, 0, 5, tzinfo=timezone.utc)
    await _tick(pipeline)

    assert {h.token_id for h in ctx.ledger.open_positions()} == {"tok1", "tok2"}


@pytest.mark.asyncio
async def test_the_first_tick_of_a_new_utc_day_resets_the_budget(tmp_path):
    now = {"t": datetime(2026, 10, 21, 23, 30, tzinfo=timezone.utc)}
    pipeline, ctx, rows, venue = _pipeline(
        tmp_path, _config(daily_limit_usd=3.0),
        markets=[_btc_market("tok1")], clock=lambda: now["t"],
    )
    await _tick(pipeline)
    pipeline.hunter.market = _btc_market("tok2")
    venue.list_market(MarketRef.from_market(pipeline.hunter.market), 0.40)

    await _tick(pipeline)                       # same day: budget spent
    assert "daily_limit_reached" in _rejections(rows)

    now["t"] = datetime(2026, 10, 22, 0, 5, tzinfo=timezone.utc)
    await _tick(pipeline)                       # new day: budget back

    assert {h.token_id for h in ctx.ledger.open_positions()} == {"tok1", "tok2"}
    assert ctx.bridge.spent_today == pytest.approx(3.0)


@pytest.mark.asyncio
async def test_a_restarted_engine_keeps_todays_spend(tmp_path):
    """Spend the whole $3 daily budget, restart (a new pipeline and Account
    over the same database), and the budget is still spent."""
    config = _config(daily_limit_usd=3.0)
    pipeline, ctx, rows, venue = _pipeline(tmp_path, config, markets=[_btc_market("tok1")])
    await _tick(pipeline)
    assert ctx.bridge.spent_today == pytest.approx(3.0)

    restarted, ctx2, rows2, venue2 = _pipeline(tmp_path, config, markets=[_btc_market("tok2")])
    assert ctx2.bridge.spent_today == pytest.approx(3.0)
    await _tick(restarted)

    assert "daily_limit_reached" in _rejections(rows2)
    assert "TRACK" not in [level for level, _, _ in rows2]


@pytest.mark.asyncio
async def test_a_model_entry_pays_its_markets_fee(tmp_path):
    market = _btc_market(fee_rate=0.05)
    pipeline, _, _, venue = _pipeline(tmp_path, _config(), markets=[market])

    await _tick(pipeline)

    # $3 at $0.40 is 7.5 shares; the fee is 7.5 x 0.05 x 0.40 x 0.60 = $0.09.
    assert venue.cash() == pytest.approx(1000.0 - 3.0 - 0.09)


# -- the fee is part of what a share costs (#51) ------------------------------
# At price 0.40 and rate 0.05 a share costs 0.40 + 0.05 x 0.40 x 0.60 = 0.412.

@pytest.mark.parametrize("fee_rate, trades", [(0.0, 1), (0.05, 0)])
@pytest.mark.asyncio
async def test_an_edge_smaller_than_the_fee_is_not_traded(tmp_path, fee_rate, trades):
    market = _btc_market(fee_rate=fee_rate)
    pipeline, _, _, venue = _pipeline(tmp_path, _config(), markets=[market])

    await _tick(pipeline, fair=0.53)  # EV 0.325 on the price, 0.286 with the fee (min 0.30)

    assert len(venue.fills) == trades


@pytest.mark.asyncio
async def test_price_bounds_apply_to_the_market_price_not_the_cost(tmp_path):
    market = _btc_market(price=0.80, fee_rate=0.05)  # costs 0.808, past PRICE_CEILING
    pipeline, _, _, venue = _pipeline(tmp_path, _config(min_ev=0.10), markets=[market])

    await _tick(pipeline, fair=0.99)

    assert len(venue.fills) == 1


# -- cash has to cover the fee too --------------------------------------------

@pytest.mark.asyncio
async def test_a_bet_downsized_to_the_cash_leaves_room_for_the_fee(tmp_path):
    market = _btc_market(fee_rate=0.05)
    # The $3 bet fits in the cash, its fee does not.
    pipeline, _, _, venue = _pipeline(tmp_path, _config(), markets=[market], cash=3.0)

    await _tick(pipeline)

    [(_, _, _, spent)] = venue.fills
    assert spent == pytest.approx(2.85)  # 3.00 / 1.05, in whole cents
    assert venue.cash() >= 0.0
