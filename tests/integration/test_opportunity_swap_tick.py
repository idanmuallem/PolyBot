"""Integration: the Opportunity swap. When cash is short for an entry, a held
position is sold to fund it only if the candidate's EV beats the position's
hold EV by MIN_IMPROVEMENT, the hold EV being judged on its sell value (the
held token's best bid minus the taker fee per share). Driven one engine tick
at a time (tests/tick_harness.py) on a FakeVenue with a real Ledger.

Held positions are valued with the assumed fee schedule (rate 0.03): at a
bid of 0.50 the fee is 0.03 * 0.25 = 0.0075 a share, a sell value of 0.4925.
The candidate is BTC at 0.30 with the brain at 0.40 (entry_k=1, no fee):
EV = 0.40 / 0.30 - 1 = 0.333."""
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

from core.fees import FeeSchedule
from core.models import MarketData
from core.trading_config import TradingConfig
from tests.tick_harness import FixedMarketScanner, make_tick_pipeline
from trading.fake_venue import FakeVenue
from trading.venue import MarketRef

CANDIDATE_FAIR = 0.40  # EV 0.333 at 0.30


def _config(**overrides):
    values = dict(
        trading_mode="dry_run", min_ev=0.10, entry_k=1.0,
        daily_limit_usd=15.0, max_bet_size_usd=3.0, max_daily_trades=10,
        min_trading_balance=1.0, loop_delay_seconds=0.01,
        take_profit_pct=0.90, stop_loss_pct=-0.90,  # out of the way
    )
    values.update(overrides)
    return TradingConfig(**values)


def _market(token, price):
    expiry = (datetime.now(timezone.utc) + timedelta(days=10)).isoformat()
    return MarketData(
        market_id=token, asset_type="Crypto::BTCUSDT", strike_price=95_000.0,
        question=f"Will BTC exceed $95,000? ({token})", market_name=f"BTC market {token}",
        initial_price=price, best_bid=price, best_ask=price, volume=500_000.0, expiry_date=expiry,
        no_market_id=f"{token}_no", fee_schedule=FeeSchedule(0.0),
    )


def _short_of_cash(tmp_path, held_post_prob, bid=0.50, mark=None, side="YES", config=None):
    """A tick pipeline holding 10 *side* shares of "held" bought at 0.50
    (YES post_prob *held_post_prob* at entry), with $2 cash left: too
    little for the $3 Stake on the candidate the scanner finds."""
    held = _market("held", 0.50)
    held_ref = MarketRef.from_market(held)
    candidate = _market("cand", 0.30)
    venue = FakeVenue(cash=7.0)
    venue.list_market(held_ref, 0.50)
    venue.list_market(MarketRef.from_market(candidate), 0.30)
    venue.buy(held_ref, side, 5.0)
    venue.set_price(held_ref, side, mark if mark is not None else bid)
    venue.set_bid(held_ref, side, bid)
    held_token = "held" if side == "YES" else "held_no"
    pipeline, ctx, rows = make_tick_pipeline(
        tmp_path, paper=venue, config=config or _config(),
        scanner=FixedMarketScanner(candidate, live_truth=97_000.0),
    )
    ctx.ledger.record_entry(token_id=held_token, condition_id=None, side=side, shares=10.0,
                            price=0.50, venue="paper", strategy="crypto",
                            pre_prob=held_post_prob, post_prob=held_post_prob, edge=0.0)
    return pipeline, ctx, rows, held_token


async def _tick(pipeline):
    with patch("brains.crypto.HybridCryptoBrain._calculate_probability", return_value=CANDIDATE_FAIR):
        await pipeline.tick()


def _open(ctx):
    return {h.token_id for h in ctx.ledger.open_positions()}


def _sales(ctx):
    return [t for t in ctx.ledger.transactions() if t["kind"] == "SELL"]


@pytest.mark.asyncio
async def test_a_position_trailing_the_candidate_by_the_margin_is_sold_at_its_bid_to_fund_it(tmp_path):
    # Hold EV = 0.50 / 0.4925 - 1 = 0.015; 0.333 >= 0.015 + 0.10.
    pipeline, ctx, rows, _ = _short_of_cash(tmp_path, held_post_prob=0.50, bid=0.50, mark=0.60)

    await _tick(pipeline)

    (sale,) = _sales(ctx)
    assert sale["reason"] == "OPPORTUNITY-SWAP"
    assert sale["price"] == pytest.approx(0.50)  # the bid, not the 0.60 mark
    assert _open(ctx) == {"cand"}
    (swap,) = [payload for level, _, payload in rows if level == "OPPORTUNITY-SWAP"]
    assert swap["hold_ev"] == pytest.approx(0.0152, abs=1e-4)
    assert swap["sell_value"] == pytest.approx(0.4925)


@pytest.mark.asyncio
async def test_a_position_trailing_by_less_than_the_margin_is_kept_and_the_entry_downsized(tmp_path):
    # Hold EV = 0.62 / 0.4925 - 1 = 0.259; 0.333 < 0.259 + 0.10.
    pipeline, ctx, rows, _ = _short_of_cash(tmp_path, held_post_prob=0.62)

    await _tick(pipeline)

    assert _sales(ctx) == []
    assert _open(ctx) == {"held", "cand"}
    downsize = next(payload for level, _, payload in rows if level == "BET-DOWNSIZE")
    assert downsize["actual_bet"] == pytest.approx(2.0)  # the cash left


@pytest.mark.asyncio
async def test_a_no_position_is_judged_on_the_no_fair_value(tmp_path):
    # YES post_prob 0.30: the NO shares are worth 0.70 against a 0.4925 sell
    # value, a hold EV of 0.42, which the candidate's 0.333 does not beat.
    pipeline, ctx, rows, held = _short_of_cash(tmp_path, held_post_prob=0.30, side="NO")

    await _tick(pipeline)

    assert _sales(ctx) == []
    assert held in _open(ctx)


@pytest.mark.asyncio
async def test_a_position_without_a_bid_is_never_swapped(tmp_path):
    pipeline, ctx, rows, _ = _short_of_cash(tmp_path, held_post_prob=0.50, bid=None, mark=0.50)

    await _tick(pipeline)

    assert _sales(ctx) == []
    assert "held" in _open(ctx)


@pytest.mark.asyncio
async def test_the_margin_comes_from_config(tmp_path):
    # Hold EV 0.015: beaten by 0.318 under the default margin, not under 0.40.
    pipeline, ctx, rows, _ = _short_of_cash(
        tmp_path, held_post_prob=0.50, config=_config(min_improvement=0.40),
    )

    await _tick(pipeline)

    assert _sales(ctx) == []
    assert "held" in _open(ctx)


def test_min_improvement_is_read_from_env(monkeypatch):
    monkeypatch.setattr("core.trading_config.load_dotenv", lambda *a, **k: None)
    monkeypatch.setenv("MIN_IMPROVEMENT", "0.15")

    assert TradingConfig.from_env().min_improvement == pytest.approx(0.15)


def test_min_improvement_defaults_to_a_round_trip_margin(monkeypatch):
    monkeypatch.setattr("core.trading_config.load_dotenv", lambda *a, **k: None)
    monkeypatch.delenv("MIN_IMPROVEMENT", raising=False)

    assert TradingConfig.from_env().min_improvement == pytest.approx(0.10)
