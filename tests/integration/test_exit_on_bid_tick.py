"""Integration: open positions exit on exactly two rules, take-profit and
stop-loss, judged on the held token's best bid (the price it could be sold
at), and every exit starts the re-entry cooldown. Driven one engine tick at a
time (tests/tick_harness.py) on a FakeVenue with a real Ledger and the
default TAKE_PROFIT_PCT / STOP_LOSS_PCT (+25% / -25%)."""
from datetime import datetime, timedelta, timezone

import pytest

from core.fees import FeeSchedule
from core.models import MarketData
from tests.tick_harness import FixedMarketScanner, levels, make_tick_pipeline
from trading.fake_venue import FakeVenue
from trading.venue import MarketRef

EXITS = {"TAKE-PROFIT", "STOP-LOSS", "EV-CONVERGENCE"}


def _market(token="held", price=0.50):
    expiry = (datetime.now(timezone.utc) + timedelta(days=10)).isoformat()
    return MarketData(
        market_id=token, asset_type="Crypto::BTCUSDT", strike_price=95_000.0,
        question=f"Will BTC exceed $95,000? ({token})", market_name=f"BTC market {token}",
        initial_price=price, best_bid=price, best_ask=price, volume=500_000.0, expiry_date=expiry, no_market_id=f"{token}_no",
        fee_schedule=FeeSchedule(0.0),
    )


def _holding(tmp_path, mark, bid, entry=0.50, scanner=None):
    """A tick pipeline holding 10 YES shares of "held" bought at *entry*,
    now marked at *mark* with *bid* as its best bid (None: no bid)."""
    market = _market(price=entry)
    ref = MarketRef.from_market(market)
    venue = FakeVenue(cash=1000.0)
    venue.list_market(ref, entry)
    venue.buy(ref, "YES", 10.0 * entry)
    venue.set_price(ref, "YES", mark)
    venue.set_bid(ref, "YES", bid)
    pipeline, ctx, rows = make_tick_pipeline(tmp_path, paper=venue, scanner=scanner)
    ctx.ledger.record_entry(token_id="held", condition_id=None, side="YES", shares=10.0,
                            price=entry, venue="paper", strategy="crypto",
                            pre_prob=entry, post_prob=entry, edge=0.0)
    return pipeline, ctx, rows, market


def _exits(rows):
    return [(level, payload) for level, _, payload in rows if level in EXITS]


@pytest.mark.asyncio
async def test_a_bid_25_percent_above_entry_takes_profit(tmp_path):
    pipeline, ctx, rows, _ = _holding(tmp_path, mark=0.70, bid=0.625)  # bid +25%

    await pipeline.tick()

    ((level, payload),) = _exits(rows)
    assert level == "TAKE-PROFIT"
    assert payload["sold"] is True
    assert payload["price"] == pytest.approx(0.625)
    assert ctx.ledger.open_positions() == []


@pytest.mark.asyncio
async def test_a_bid_25_percent_below_entry_stops_loss(tmp_path):
    pipeline, ctx, rows, _ = _holding(tmp_path, mark=0.40, bid=0.375)  # bid -25%

    await pipeline.tick()

    ((level, payload),) = _exits(rows)
    assert level == "STOP-LOSS"
    assert payload["sold"] is True
    assert ctx.ledger.open_positions() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("mark, bid", [
    (0.70, 0.55),   # mark +40%, bid only +10%
    (0.30, 0.45),   # mark -40%, bid only -10%
])
async def test_a_mark_past_a_threshold_with_the_bid_inside_is_held(tmp_path, mark, bid):
    pipeline, ctx, rows, _ = _holding(tmp_path, mark=mark, bid=bid)

    await pipeline.tick()

    assert _exits(rows) == []
    assert {h.token_id for h in ctx.ledger.open_positions()} == {"held"}


@pytest.mark.asyncio
@pytest.mark.parametrize("mark", [0.20, 0.90])
async def test_a_position_with_no_bid_is_left_alone(tmp_path, mark):
    pipeline, ctx, rows, _ = _holding(tmp_path, mark=mark, bid=None)

    await pipeline.tick()

    assert _exits(rows) == []
    assert {h.token_id for h in ctx.ledger.open_positions()} == {"held"}


@pytest.mark.asyncio
async def test_a_ten_percent_fall_exits_nothing(tmp_path):
    """The retired EV-convergence rule sold anything below -10% on the mark."""
    pipeline, ctx, rows, _ = _holding(tmp_path, mark=0.44, bid=0.44)  # -12%

    await pipeline.tick()

    assert _exits(rows) == []
    assert {h.token_id for h in ctx.ledger.open_positions()} == {"held"}


@pytest.mark.asyncio
async def test_a_partial_exit_starts_no_cooldown_until_the_rest_sells(tmp_path):
    pipeline, ctx, rows, market = _holding(tmp_path, mark=0.70, bid=0.65)
    venue = ctx.venues["paper"]
    venue.limit_depth(MarketRef.from_market(market), "YES", 4.0)

    await pipeline.tick()  # sells 4 of 10

    ((level, payload),) = _exits(rows)
    assert payload["shares"] == pytest.approx(4.0)
    assert pipeline.gate.exit_cooldown_until("held") is None

    venue.limit_depth(MarketRef.from_market(market), "YES", 100.0)
    await pipeline.tick()  # sells the remaining 6

    assert ctx.ledger.open_positions() == []
    assert pipeline.gate.exit_cooldown_until("held") is not None


@pytest.mark.asyncio
async def test_after_a_take_profit_the_market_is_skipped_for_the_cooldown(tmp_path):
    market = _market(price=0.50)
    pipeline, ctx, rows, market = _holding(
        tmp_path, mark=0.70, bid=0.65, scanner=FixedMarketScanner(market, live_truth=97_000.0),
    )

    await pipeline.tick()

    assert "TAKE-PROFIT" in levels(rows)
    skip = next(payload for level, _, payload in rows if level == "SCAN-SKIP")
    assert skip["reason"] == "exit_cooldown"
    until = datetime.fromisoformat(skip["until"])
    assert until - datetime.now(timezone.utc) > timedelta(hours=23)
    assert ctx.ledger.open_positions() == []
