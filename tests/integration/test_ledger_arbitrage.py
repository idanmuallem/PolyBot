"""Integration: arbitrage baskets record every leg fill and unwind sale in
the Ledger, tagged strategy `arbitrage` with the basket's group_id and the
active venue, and paper arbitrage fills show up in dashboard stats and
transactions (#14, #19).

Driven one engine tick at a time (tests/tick_harness.py): a strategy emits
the basket's legs, the executor trades on a FakeVenue, and a real Ledger
lives on tmp_path. A leg's fill is set by its listed price: $1 at a listed
price p buys 1/p shares, and an unlisted leg never fills. Resolutions are
covered at the Ledger seam (tests/unit/test_ledger.py): a resolution of an
arbitrage leg inherits its strategy and group_id from the open position.
"""
import pytest

import store.writer as sw
import store.reader as sr
from core.fees import FeeSchedule
from core.models import MarketData
from core.trading_config import TradingConfig
from tests.tick_harness import FixedSignals, live_fake, make_tick_pipeline
from trading.fake_venue import FakeVenue
from trading.strategies.base import StrategySignal
from trading.venue import MarketRef

GROUP = "event_sum:evt1"


def _make_pipeline(tmp_path, live=None):
    config = TradingConfig(
        trading_mode="dry_run", min_ev=0.30, bankroll_usd=1000.0,
        daily_limit_usd=15.0, max_bet_size_usd=3.0,
        max_daily_trades=10, min_trading_balance=1.0, loop_delay_seconds=0.01,
    )
    config.arbitrage_order_timeout_seconds = 0.05
    pipeline, ctx, _ = make_tick_pipeline(
        tmp_path, paper=FakeVenue(cash=1000.0), live=live, config=config,
    )
    return pipeline, ctx


def _signal(token_id, price, bet_amount_usd=1.0, fee_rate=0.0):
    market = MarketData(
        market_id=token_id, asset_type="Arbitrage::EventSum", strike_price=0.0,
        question=f"Outcome {token_id}?", market_name=f"Test Event - {token_id}",
        initial_price=price, volume=100_000.0, no_market_id=f"{token_id}_no",
        condition_id=f"cond_{token_id}", slug=f"slug-{token_id}",
        fee_schedule=FeeSchedule(fee_rate),
    )
    return StrategySignal(
        market=market, side="YES", price=price, bet_amount_usd=bet_amount_usd,
        strategy_type="arbitrage", reasoning="test", group_id=GROUP, edge=0.10,
    )


async def _run(pipeline, signals, listed_prices, sell_ok=True):
    """List each leg's market on every FakeVenue at *listed_prices*
    {token: price} (unlisted legs never fill), then run one tick in which the
    strategy emits the basket."""
    for venue in pipeline.venues.values():
        for signal in signals:
            price = listed_prices.get(signal.market.market_id)
            if price is not None:
                venue.list_market(MarketRef.from_market(signal.market), price)
        if not sell_ok:
            venue.sell = lambda *args, **kwargs: False
    pipeline.strategies = [FixedSignals(signals)]
    await pipeline.tick()


def _kinds(ledger):
    return [(t["kind"], t["token_id"], t["shares"]) for t in reversed(ledger.transactions())]


@pytest.mark.asyncio
async def test_filled_basket_records_every_leg_as_an_arbitrage_entry(tmp_path):
    pipeline, ctx = _make_pipeline(tmp_path)

    # $1 per leg at $0.40 fills 2.5 shares each.
    await _run(pipeline, [_signal("tokA", 0.40), _signal("tokB", 0.40)], {"tokA": 0.40, "tokB": 0.40})

    rows = ctx.ledger.transactions()
    assert sorted((r["kind"], r["token_id"]) for r in rows) == [("BUY", "tokA"), ("BUY", "tokB")]
    assert {(r["strategy"], r["group_id"], r["venue"]) for r in rows} == {("arbitrage", GROUP, "paper")}
    held = {h.token_id: h for h in ctx.ledger.open_positions()}
    assert held["tokA"].shares == pytest.approx(2.5)
    assert held["tokA"].entry_price == pytest.approx(0.40)
    assert held["tokA"].condition_id == "cond_tokA"
    assert held["tokB"].shares == pytest.approx(2.5)


@pytest.mark.asyncio
async def test_paper_arbitrage_fills_appear_in_dashboard_stats_and_transactions(tmp_path):
    pipeline, ctx = _make_pipeline(tmp_path)
    db = ctx.db_path

    await _run(pipeline, [_signal("tokA", 0.40), _signal("tokB", 0.40)], {"tokA": 0.40, "tokB": 0.40})

    assert sr.get_trade_stats(db)["total_trades"] == 2
    tx = sr.fetch_transactions(db)
    assert sorted(tx["Market Name"]) == ["Test Event - tokA", "Test Event - tokB"]
    assert set(tx["Type"]) == {"BUY"}


@pytest.mark.asyncio
async def test_surplus_trim_is_recorded_as_a_sale_leaving_the_matched_set_held(tmp_path):
    pipeline, ctx = _make_pipeline(tmp_path)

    # tokA fills 5 shares at $0.20, tokB 2.5 at $0.40: 2.5 tokA are surplus.
    await _run(pipeline, [_signal("tokA", 0.30), _signal("tokB", 0.40)], {"tokA": 0.20, "tokB": 0.40})

    sale = [t for t in ctx.ledger.transactions() if t["kind"] == "SELL"]
    assert len(sale) == 1
    assert (sale[0]["token_id"], sale[0]["shares"], sale[0]["reason"]) == ("tokA", 2.5, "ARBITRAGE-TRIM")
    assert (sale[0]["strategy"], sale[0]["group_id"]) == ("arbitrage", GROUP)
    held = {h.token_id: h.shares for h in ctx.ledger.open_positions()}
    assert held == {"tokA": pytest.approx(2.5), "tokB": pytest.approx(2.5)}


@pytest.mark.asyncio
async def test_dashboard_labels_arbitrage_trim_and_unwind_sales(tmp_path):
    trimmed, ctx = _make_pipeline(tmp_path)
    db = ctx.db_path
    await _run(trimmed, [_signal("tokA", 0.30), _signal("tokB", 0.40)], {"tokA": 0.20, "tokB": 0.40})
    unwound, _ = _make_pipeline(tmp_path)
    await _run(unwound, [_signal("tokC", 0.30), _signal("tokD", 0.35)], {"tokC": 0.25})

    labels = set(sr.fetch_transactions(db)["Type"])
    assert {"SELL (Arb Trim)", "SELL (Arb Unwind)"} <= labels


@pytest.mark.asyncio
async def test_incomplete_basket_unwind_is_recorded_and_leaves_nothing_held(tmp_path):
    pipeline, ctx = _make_pipeline(tmp_path)

    # tokA fills 4 shares at $0.25; tokB is never listed, so never fills.
    await _run(pipeline, [_signal("tokA", 0.30), _signal("tokB", 0.35)], {"tokA": 0.25})

    assert _kinds(ctx.ledger) == [("BUY", "tokA", 4.0), ("SELL", "tokA", 4.0)]
    assert ctx.ledger.transactions()[0]["reason"] == "ARBITRAGE-UNWIND"
    assert {t["group_id"] for t in ctx.ledger.transactions()} == {GROUP}
    assert ctx.ledger.open_positions() == []


@pytest.mark.asyncio
async def test_unprofitable_basket_unwind_is_recorded_and_leaves_nothing_held(tmp_path):
    pipeline, ctx = _make_pipeline(tmp_path)

    # $1 per leg at $0.50 buys 2 shares each: the basket costs its full $1 payout.
    await _run(pipeline, [_signal("tokA", 0.50), _signal("tokB", 0.50)], {"tokA": 0.50, "tokB": 0.50})

    sales = [t for t in ctx.ledger.transactions() if t["kind"] == "SELL"]
    assert sorted(t["token_id"] for t in sales) == ["tokA", "tokB"]
    assert {t["reason"] for t in sales} == {"ARBITRAGE-UNWIND"}
    assert ctx.ledger.open_positions() == []


@pytest.mark.asyncio
async def test_failed_unwind_sale_is_not_recorded_so_the_leg_stays_held(tmp_path):
    pipeline, ctx = _make_pipeline(tmp_path)

    await _run(pipeline, [_signal("tokA", 0.30), _signal("tokB", 0.35)], {"tokA": 0.25}, sell_ok=False)

    assert _kinds(ctx.ledger) == [("BUY", "tokA", 4.0)]
    assert [h.token_id for h in ctx.ledger.open_positions()] == ["tokA"]


@pytest.mark.asyncio
async def test_partial_basket_completion_adds_only_the_missing_leg(tmp_path):
    pipeline, ctx = _make_pipeline(tmp_path)
    # tokA was bought by an earlier attempt and is still held.
    ctx.ledger.record_entry(
        token_id="tokA", condition_id="cond_tokA", side="YES", shares=3.0, price=0.30,
        venue="paper", strategy="arbitrage", group_id=GROUP,
    )

    # Only tokB is bought: $1 at $0.40 fills 2.5 shares.
    await _run(pipeline, [_signal("tokA", 0.30), _signal("tokB", 0.40)], {"tokB": 0.40})

    buys = [t for t in ctx.ledger.transactions() if t["kind"] == "BUY"]
    assert sorted(t["token_id"] for t in buys) == ["tokA", "tokB"]
    held = {h.token_id: (h.shares, h.group_id) for h in ctx.ledger.open_positions()}
    assert held == {"tokA": (pytest.approx(3.0), GROUP), "tokB": (pytest.approx(2.5), GROUP)}


@pytest.mark.asyncio
async def test_basket_filled_after_switching_live_is_tagged_live(tmp_path):
    pipeline, ctx = _make_pipeline(tmp_path, live=live_fake(cash=1000.0))
    sw.write_live_trading_requested(ctx.db_path, True)

    await _run(pipeline, [_signal("tokA", 0.40), _signal("tokB", 0.40)], {"tokA": 0.40, "tokB": 0.40})

    assert {t["venue"] for t in ctx.ledger.transactions()} == {"live"}
    assert ctx.ledger.open_positions(venue="paper") == []


@pytest.mark.asyncio
async def test_partly_filled_basket_that_clears_the_margin_on_actual_cost_is_kept(tmp_path):
    pipeline, ctx = _make_pipeline(tmp_path)
    signals = [_signal("tokA", 0.40), _signal("tokB", 0.40)]
    # Only 1 share of tokA is on offer: $0.40 of its $1 bet is spent.
    pipeline.venues["paper"].limit_depth(MarketRef.from_market(signals[0].market), "YES", 1.0)

    await _run(pipeline, signals, {"tokA": 0.40, "tokB": 0.40})

    held = {h.token_id: h.shares for h in ctx.ledger.open_positions()}
    assert held == {"tokA": pytest.approx(1.0), "tokB": pytest.approx(1.0)}
    sales = [(t["token_id"], t["shares"], t["reason"]) for t in ctx.ledger.transactions() if t["kind"] == "SELL"]
    assert sales == [("tokB", 1.5, "ARBITRAGE-TRIM")]


@pytest.mark.asyncio
async def test_partly_filled_basket_that_misses_the_margin_on_actual_cost_is_unwound(tmp_path):
    pipeline, ctx = _make_pipeline(tmp_path)
    signals = [_signal("tokA", 0.50), _signal("tokB", 0.50)]
    pipeline.venues["paper"].limit_depth(MarketRef.from_market(signals[0].market), "YES", 1.0)

    await _run(pipeline, signals, {"tokA": 0.50, "tokB": 0.50})

    assert {t["reason"] for t in ctx.ledger.transactions() if t["kind"] == "SELL"} == {"ARBITRAGE-UNWIND"}
    assert ctx.ledger.open_positions() == []


@pytest.mark.asyncio
async def test_venue_fees_count_toward_the_basket_cost(tmp_path):
    pipeline, ctx = _make_pipeline(tmp_path)
    # $0.96 a set clears the margin on price alone; the fees (rate 0.10 x
    # p x (1 - p) a share, $0.05 a set) take it past $1.
    signals = [_signal("tokA", 0.48, fee_rate=0.10), _signal("tokB", 0.48, fee_rate=0.10)]

    await _run(pipeline, signals, {"tokA": 0.48, "tokB": 0.48})

    assert {t["reason"] for t in ctx.ledger.transactions() if t["kind"] == "SELL"} == {"ARBITRAGE-UNWIND"}
    assert ctx.ledger.open_positions() == []


@pytest.mark.asyncio
async def test_held_leg_fees_count_toward_the_cost_of_completing_a_basket(tmp_path):
    pipeline, ctx = _make_pipeline(tmp_path)
    # tokA is known only from the Ledger, as after a restart.
    ctx.ledger.record_entry(
        token_id="tokA", condition_id="cond_tokA", side="YES", shares=3.0, price=0.48,
        venue="paper", strategy="arbitrage", group_id=GROUP,
    )
    # $0.96 a set clears the margin on price alone; tokA's fee (rate 0.10 x
    # 0.48 x 0.52, $0.025 a share) leaves less than the required $0.02.
    signals = [_signal("tokA", 0.48, fee_rate=0.10), _signal("tokB", 0.48)]

    await _run(pipeline, signals, {"tokB": 0.48})

    sales = [(t["token_id"], t["reason"]) for t in ctx.ledger.transactions() if t["kind"] == "SELL"]
    assert sales == [("tokB", "ARBITRAGE-UNWIND")]
    assert [h.token_id for h in ctx.ledger.open_positions()] == ["tokA"]


# -- Live run: leg orders rest on the book until cancelled (#47) --------------
# $1 per leg at $0.40 orders 2.5 shares.

def _live_basket(tmp_path):
    live = live_fake(cash=1000.0)
    pipeline, ctx = _make_pipeline(tmp_path, live=live)
    sw.write_live_trading_requested(ctx.db_path, True)
    return pipeline, ctx, live, [_signal("tokA", 0.40), _signal("tokB", 0.40)]


def _rest(live, signal, matched, at_cancel=0.0):
    live.rest_limit_buys(MarketRef.from_market(signal.market), "YES", matched, at_cancel=at_cancel)


def _held(ledger):
    return {h.token_id: (h.shares, h.order_id) for h in ledger.open_positions()}


@pytest.mark.asyncio
async def test_a_basket_with_every_leg_filled_leaves_no_resting_order(tmp_path):
    pipeline, ctx, live, signals = _live_basket(tmp_path)
    _rest(live, signals[0], matched=1.0)

    await _run(pipeline, signals, {"tokA": 0.40, "tokB": 0.40})

    assert live.resting_order_ids() == []
    assert _held(ctx.ledger) == {"tokA": (pytest.approx(1.0), None), "tokB": (pytest.approx(1.0), None)}


@pytest.mark.asyncio
@pytest.mark.parametrize("matched", [1.0, 0.0], ids=["basket-complete", "basket-incomplete"])
async def test_shares_matched_before_the_cancel_took_effect_are_recorded(tmp_path, matched):
    pipeline, ctx, live, signals = _live_basket(tmp_path)
    _rest(live, signals[0], matched=matched, at_cancel=2.0 - matched)
    _rest(live, signals[1], matched=2.0)

    await _run(pipeline, signals, {"tokA": 0.40, "tokB": 0.40})

    assert _held(ctx.ledger) == {"tokA": (pytest.approx(2.0), None), "tokB": (pytest.approx(2.0), None)}
    assert pipeline.account.snapshot().spent_today == pytest.approx(1.6)
    assert [p.shares for p in live.open_positions()] == [pytest.approx(2.0), pytest.approx(2.0)]


@pytest.mark.asyncio
async def test_a_leg_whose_cancel_fails_stays_followed_until_it_succeeds(tmp_path):
    pipeline, ctx, live, signals = _live_basket(tmp_path)
    _rest(live, signals[0], matched=1.0)
    live.fail_cancels()

    await _run(pipeline, signals, {"tokA": 0.40, "tokB": 0.40})

    [order_id] = live.resting_order_ids()
    # Recorded at its ordered size while the order may still fill; the other
    # leg is trimmed to what tokA has matched so far.
    assert _held(ctx.ledger) == {"tokA": (pytest.approx(2.5), order_id), "tokB": (pytest.approx(1.0), None)}

    pipeline.strategies = []
    live.restore_cancels()
    await pipeline.tick()

    assert live.resting_order_ids() == []
    assert _held(ctx.ledger) == {"tokA": (pytest.approx(1.0), None), "tokB": (pytest.approx(1.0), None)}


@pytest.mark.asyncio
async def test_an_unreadable_leg_is_settled_after_a_restart(tmp_path):
    pipeline, ctx, live, signals = _live_basket(tmp_path)
    _rest(live, signals[0], matched=1.0)
    live.fail_order_reads()

    await _run(pipeline, signals, {"tokA": 0.40, "tokB": 0.40})

    assert {token: shares for token, (shares, order) in _held(ctx.ledger).items() if order} == {
        "tokA": pytest.approx(2.5), "tokB": pytest.approx(2.5),
    }

    live.restore_order_reads()
    restarted, ctx = _make_pipeline(tmp_path, live=live)
    await restarted.tick()

    assert _held(ctx.ledger) == {"tokA": (pytest.approx(1.0), None), "tokB": (pytest.approx(2.5), None)}


@pytest.mark.asyncio
async def test_an_unwound_leg_that_may_still_rest_keeps_only_what_matches_later(tmp_path):
    pipeline, ctx, live, signals = _live_basket(tmp_path)
    _rest(live, signals[0], matched=1.0)
    _rest(live, signals[1], matched=0.0)
    live.fail_cancels()

    await _run(pipeline, signals, {"tokA": 0.40, "tokB": 0.40})

    # tokA's 1 matched share is sold back; both orders are still out there.
    assert [(t["token_id"], t["shares"]) for t in ctx.ledger.transactions() if t["kind"] == "SELL"] == [("tokA", 1.0)]
    assert {token: shares for token, (shares, _) in _held(ctx.ledger).items()} == {
        "tokA": pytest.approx(1.5), "tokB": pytest.approx(2.5),
    }

    pipeline.strategies = []
    live.restore_cancels()
    await pipeline.tick()

    assert ctx.ledger.open_positions() == []
    assert sorted((t["kind"], t["token_id"], t["shares"]) for t in ctx.ledger.transactions()) == [
        ("BUY", "tokA", 1.0), ("BUY", "tokB", 2.5), ("SELL", "tokA", 1.0), ("UNFILLED", "tokB", 2.5),
    ]


@pytest.mark.asyncio
async def test_a_basket_is_not_completed_around_a_leg_whose_order_is_unsettled(tmp_path):
    pipeline, ctx, live, signals = _live_basket(tmp_path)
    ctx.ledger.record_entry(
        token_id="tokA", condition_id="cond_tokA", side="YES", shares=2.5, price=0.40,
        venue="live", strategy="arbitrage", group_id=GROUP, order_id="gone",
    )
    live.fail_order_reads()

    await _run(pipeline, signals, {"tokA": 0.40, "tokB": 0.40})

    assert [h.token_id for h in ctx.ledger.open_positions()] == ["tokA"]
    assert live.fills == []
