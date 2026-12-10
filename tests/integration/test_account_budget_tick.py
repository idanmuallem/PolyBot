"""Integration: the Account's budget (spend limits, one trade counter, the
daily reset) applies identically to model and arbitrage entries, driven one
engine tick at a time (tests/tick_harness.py) on a FakeVenue with a real
Ledger. The rules themselves are covered at the Account seam in
tests/unit/test_account_budget.py."""
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

from core.fees import FeeSchedule
from core.models import MarketData
from core.trading_config import TradingConfig
from tests.tick_harness import FixedMarketScanner, FixedSignals, make_tick_pipeline
from trading.fake_venue import FakeVenue
from trading.strategies.base import StrategySignal
from trading.venue import MarketRef

GROUP = "event_sum:evt1"


def _config(**overrides):
    values = dict(
        trading_mode="dry_run", min_ev=0.30, bankroll_usd=1000.0,
        daily_limit_usd=15.0, crypto_daily_limit_usd=15.0, arbitrage_daily_limit_usd=15.0,
        max_bet_size_usd=3.0, max_daily_trades=10, min_trading_balance=1.0,
        loop_delay_seconds=0.01, pricing_mode="legacy", enable_arbitrage=False,
    )
    values.update(overrides)
    config = TradingConfig(**values)
    config.arbitrage_order_timeout_seconds = 0.05
    return config


def _btc_market(token="tok1", price=0.40, fee_rate=0.0):
    expiry = (datetime.now(timezone.utc) + timedelta(days=10)).isoformat()
    return MarketData(
        market_id=token, asset_type="Crypto::BTCUSDT", strike_price=95_000.0,
        question=f"Will BTC exceed $95,000? ({token})", market_name=f"BTC market {token}",
        initial_price=price, volume=500_000.0, expiry_date=expiry, no_market_id=f"{token}_no",
        fee_schedule=FeeSchedule(fee_rate),
    )


def _leg(token_id, price=0.40, fee_rate=0.0):
    market = MarketData(
        market_id=token_id, asset_type="Arbitrage::EventSum", strike_price=0.0,
        question=f"Outcome {token_id}?", market_name=f"Test Event - {token_id}",
        initial_price=price, volume=100_000.0, no_market_id=f"{token_id}_no",
        condition_id=f"cond_{token_id}", slug=f"slug-{token_id}",
        fee_schedule=FeeSchedule(fee_rate),
    )
    return StrategySignal(
        market=market, side="YES", price=price, bet_amount_usd=1.0,
        strategy_type="arbitrage", reasoning="test", group_id=GROUP, edge=0.10,
    )


def _pipeline(tmp_path, config, markets=(), legs=(), clock=None, cash=1000.0):
    venue = FakeVenue(cash=cash)
    for market in markets:
        venue.list_market(MarketRef.from_market(market), market.initial_price)
    for leg in legs:
        venue.list_market(MarketRef.from_market(leg.market), leg.price)
    scanner = FixedMarketScanner(markets[0], live_truth=97_000.0) if markets else None
    pipeline, ctx, rows = make_tick_pipeline(
        tmp_path, paper=venue, config=config, scanner=scanner, clock=clock,
    )
    if legs:
        pipeline.strategies = [FixedSignals(list(legs))]
    return pipeline, ctx, rows, venue


async def _tick(pipeline, fair=0.70):
    # By default the brain sees a 0.70 fair value for a market priced 0.40:
    # EV clears min_ev and Kelly sizes far past the $3 max-bet ceiling.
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
async def test_arbitrage_fills_are_spent_and_refresh_cash(tmp_path):
    pipeline, ctx, rows, venue = _pipeline(
        tmp_path, _config(enable_arbitrage=True), legs=[_leg("tokA"), _leg("tokB")],
    )

    await _tick(pipeline)

    assert pipeline.account.snapshot().spent_today == pytest.approx(2.0)
    assert ctx.bridge.spent_today == pytest.approx(2.0)
    assert venue.cash() == pytest.approx(998.0)
    assert pipeline.account.cash == pytest.approx(998.0)
    assert ctx.bridge.current_balance == pytest.approx(998.0)


@pytest.mark.asyncio
async def test_arbitrage_and_model_trades_share_one_daily_trade_counter(tmp_path):
    """Two arbitrage legs fill; with max_daily_trades=2 the model entry in
    the same tick is refused before any order is placed."""
    pipeline, ctx, rows, venue = _pipeline(
        tmp_path, _config(enable_arbitrage=True, max_daily_trades=2),
        markets=[_btc_market()], legs=[_leg("tokA"), _leg("tokB")],
    )

    await _tick(pipeline)

    assert "global_daily_trade_limit_would_be_exceeded" in _rejections(rows)
    assert "TRACK" not in [level for level, _, _ in rows]
    assert {h.token_id for h in ctx.ledger.open_positions()} == {"tokA", "tokB"}


@pytest.mark.asyncio
async def test_model_trades_refused_at_the_strategy_trade_count(tmp_path):
    pipeline, ctx, rows, venue = _pipeline(
        tmp_path, _config(crypto_max_daily_trades=1), markets=[_btc_market("tok1")],
    )
    await _tick(pipeline)
    pipeline.hunter.market = _btc_market("tok2")
    venue.list_market(MarketRef.from_market(pipeline.hunter.market), 0.40)

    await _tick(pipeline)

    assert "daily_trade_limit_would_be_exceeded" in _rejections(rows)
    assert {h.token_id for h in ctx.ledger.open_positions()} == {"tok1"}


@pytest.mark.asyncio
async def test_the_first_tick_of_a_new_utc_day_resets_the_budget(tmp_path):
    now = {"t": datetime(2026, 10, 21, 23, 30, tzinfo=timezone.utc)}
    pipeline, ctx, rows, venue = _pipeline(
        tmp_path, _config(daily_limit_usd=3.0, crypto_daily_limit_usd=3.0),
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
    config = _config(daily_limit_usd=3.0, crypto_daily_limit_usd=3.0)
    pipeline, ctx, rows, venue = _pipeline(tmp_path, config, markets=[_btc_market("tok1")])
    await _tick(pipeline)
    assert ctx.bridge.spent_today == pytest.approx(3.0)

    restarted, ctx2, rows2, venue2 = _pipeline(tmp_path, config, markets=[_btc_market("tok2")])
    assert ctx2.bridge.spent_today == pytest.approx(3.0)
    await _tick(restarted)

    assert "daily_limit_reached" in _rejections(rows2)
    assert "TRACK" not in [level for level, _, _ in rows2]


@pytest.mark.asyncio
async def test_partly_filled_arbitrage_spend_is_the_same_after_a_restart(tmp_path):
    """Half of each $1 leg fills (1.25 shares at 0.40): $1.00 is spent, and a
    restarted engine restores that same $1.00 from the Ledger."""
    config = _config(enable_arbitrage=True)
    pipeline, ctx, rows, venue = _pipeline(tmp_path, config, legs=[_leg("tokA"), _leg("tokB")])
    poll = venue.poll_limit_orders
    venue.poll_limit_orders = lambda orders: {oid: filled / 2 for oid, filled in poll(orders).items()}

    await _tick(pipeline)

    assert ctx.bridge.spent_today == pytest.approx(1.0)
    _, restarted_ctx, _, _ = _pipeline(tmp_path, config)
    assert restarted_ctx.bridge.spent_today == pytest.approx(1.0)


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


@pytest.mark.parametrize("fee_rate, bet", [
    (0.0, 2.0),                          # 0.25 x 16 x (0.70 - 0.40) / 0.60
    (0.05, 4.0 * 0.288 / 0.588),         # 0.25 x 16 x (0.70 - 0.412) / (1 - 0.412)
])
@pytest.mark.asyncio
async def test_kelly_sizes_on_the_fee_inclusive_cost(tmp_path, fee_rate, bet):
    market = _btc_market(fee_rate=fee_rate)
    config = _config(bankroll_usd=16.0, kelly_fraction=0.25)
    pipeline, _, _, venue = _pipeline(tmp_path, config, markets=[market])

    await _tick(pipeline)

    [(_, _, _, spent)] = venue.fills
    assert spent == pytest.approx(bet)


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


@pytest.mark.asyncio
async def test_a_basket_whose_fees_do_not_fit_in_cash_is_not_placed(tmp_path):
    legs = [_leg("tokA", fee_rate=0.05), _leg("tokB", fee_rate=0.05)]
    # $2 of legs needs $0.10 of room for fees.
    pipeline, _, rows, venue = _pipeline(tmp_path, _config(enable_arbitrage=True), legs=legs, cash=2.04)

    await pipeline.tick()

    assert venue.fills == []
    assert _rejections(rows) == ["insufficient_cash"]
