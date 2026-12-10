"""A live sell is a resting limit order: only what matched is a sale (#56).

One engine tick at a time on a FakeVenue standing in for the CLOB, with a
real Ledger and a movable clock. The held position is far past take-profit,
so the first tick sells it.
"""
from datetime import datetime, timedelta, timezone

import pytest

import ui.data_manager as dm
from tests.tick_harness import levels, live_fake, make_tick_pipeline
from trading.fake_venue import FakeVenue
from trading.sell_orders import SELL_GRACE
from trading.venue import MarketRef

BTC = MarketRef(yes_token_id="btc-yes", no_token_id="btc-no", condition_id="0xbtc", slug="btc-100k")


class Clock:
    def __init__(self):
        self.now = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)

    def __call__(self):
        return self.now

    def pass_grace(self):
        self.now += SELL_GRACE + timedelta(seconds=1)


def _engine(tmp_path, live, clock):
    pipeline, ctx, rows = make_tick_pipeline(
        tmp_path, paper=FakeVenue(), live=live, active="live", clock=clock,
    )
    dm.write_live_trading_requested(ctx.db_path, True)
    return pipeline, ctx, rows


def _holding_10_shares_in_profit(tmp_path, matched=0.0, at_cancel=0.0):
    live, clock = live_fake(cash=100.0), Clock()
    pipeline, ctx, rows = _engine(tmp_path, live, clock)
    live.list_market(BTC, yes_price=0.40)
    live.buy(BTC, "YES", 4.0)
    ctx.ledger.record_entry(token_id="btc-yes", condition_id="0xbtc", side="YES", shares=10.0,
                            price=0.40, venue="live", strategy="crypto")
    live.set_price(BTC, "YES", 0.80)
    live.rest_sells(matched=matched, at_cancel=at_cancel)
    return pipeline, ctx, rows, live, clock


def _sales(ctx):
    return [t for t in ctx.ledger.transactions() if t["kind"] == "SELL"]


def _held(ctx):
    return [h.shares for h in ctx.ledger.open_positions(venue="live")]


@pytest.mark.asyncio
async def test_an_accepted_unfilled_sell_is_not_a_sale(tmp_path):
    pipeline, ctx, rows, live, _ = _holding_10_shares_in_profit(tmp_path)

    await pipeline.tick()
    await pipeline.tick()

    assert _sales(ctx) == []
    assert _held(ctx) == [10.0]
    assert len(live.resting_order_ids()) == 1  # one order, not one per tick
    assert "RECONCILE-DRIFT" not in levels(rows)


@pytest.mark.asyncio
async def test_a_sell_matched_at_once_is_recorded_at_once(tmp_path):
    pipeline, ctx, _, _, _ = _holding_10_shares_in_profit(tmp_path, matched=10.0)

    await pipeline.tick()

    assert [(s["shares"], s["reason"]) for s in _sales(ctx)] == [(10.0, "TAKE-PROFIT")]
    assert _held(ctx) == []
    assert ctx.ledger.sell_orders() == []


@pytest.mark.asyncio
async def test_a_partly_filled_sell_records_only_the_matched_shares(tmp_path):
    pipeline, ctx, _, live, clock = _holding_10_shares_in_profit(tmp_path, matched=3.0, at_cancel=1.0)
    await pipeline.tick()
    assert _sales(ctx) == []  # still resting: may fill more

    live.rest_sells()  # the next order matches nothing
    clock.pass_grace()
    await pipeline.tick()

    assert [s["shares"] for s in _sales(ctx)] == [4.0]
    assert _held(ctx) == [6.0]
    assert len(live.cancelled) == 1
    # The rest is managed again: a new order for what is still held.
    assert [o.shares for o in ctx.ledger.sell_orders()] == [6.0]


@pytest.mark.asyncio
async def test_a_resting_sell_is_cancelled_after_a_restart(tmp_path):
    pipeline, ctx, _, live, clock = _holding_10_shares_in_profit(tmp_path)
    await pipeline.tick()
    [order_id] = live.resting_order_ids()

    clock.pass_grace()
    restarted, ctx, _ = _engine(tmp_path, live, clock)
    await restarted.tick()

    assert live.cancelled == [order_id]
    assert _sales(ctx) == []
    assert _held(ctx) == [10.0]


@pytest.mark.asyncio
async def test_a_resting_live_sell_is_followed_after_switching_to_paper(tmp_path):
    pipeline, ctx, _, live, clock = _holding_10_shares_in_profit(tmp_path)
    await pipeline.tick()

    dm.write_live_trading_requested(ctx.db_path, False)
    clock.pass_grace()
    await pipeline.tick()

    assert live.resting_order_ids() == []
    assert ctx.ledger.sell_orders() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("fail, restore", [
    ("fail_cancels", "restore_cancels"),
    ("fail_order_reads", "restore_order_reads"),
])
async def test_a_failed_cancel_or_unreadable_fill_is_not_done(tmp_path, fail, restore):
    pipeline, ctx, _, live, clock = _holding_10_shares_in_profit(tmp_path, matched=3.0)
    await pipeline.tick()
    getattr(live, fail)()
    clock.pass_grace()

    await pipeline.tick()

    assert _sales(ctx) == []
    assert _held(ctx) == [10.0]
    assert len(ctx.ledger.sell_orders()) == 1  # still followed

    getattr(live, restore)()
    live.rest_sells()
    await pipeline.tick()

    assert [s["shares"] for s in _sales(ctx)] == [3.0]
    assert _held(ctx) == [7.0]


@pytest.mark.asyncio
@pytest.mark.parametrize("matched, sold, held", [(0.0, [], [10.0]), (3.0, [3.0], [7.0])])
async def test_a_sell_the_exchange_cancelled_is_settled_at_its_matched_size(tmp_path, matched, sold, held):
    pipeline, ctx, _, live, clock = _holding_10_shares_in_profit(tmp_path, matched=matched)
    await pipeline.tick()
    [order_id] = live.resting_order_ids()
    live.cancel_on_exchange(order_id)
    live.rest_sells()
    clock.pass_grace()

    await pipeline.tick()

    assert [s["shares"] for s in _sales(ctx)] == sold
    assert _held(ctx) == held
    assert order_id not in [o.order_id for o in ctx.ledger.sell_orders()]


@pytest.mark.parametrize("age", [timedelta(0), SELL_GRACE + timedelta(seconds=1)])
def test_raising_cash_waits_for_a_resting_sell(tmp_path, age):
    """Just past the grace period too: the next tick has yet to try its cancel."""
    pipeline, ctx, _, live, clock = _holding_10_shares_in_profit(tmp_path)
    eth = MarketRef(yes_token_id="eth-yes", condition_id="0xeth", slug="eth")
    live.list_market(eth, yes_price=0.50)
    live.buy(eth, "YES", 5.0)
    pipeline.venue = live

    assert ctx.portfolio_manager.free_up_capital(1000.0, lambda *a: None) is False
    clock.now += age
    assert ctx.portfolio_manager.free_up_capital(1000.0, lambda *a: None) is False

    assert len(live.resting_order_ids()) == 1


@pytest.mark.asyncio
async def test_a_stuck_sell_does_not_block_raising_cash_elsewhere(tmp_path):
    pipeline, ctx, _, live, clock = _holding_10_shares_in_profit(tmp_path)
    await pipeline.tick()
    [stuck] = live.resting_order_ids()
    live.fail_cancels()
    clock.pass_grace()
    await pipeline.tick()  # its cancel is refused: still followed
    clock.pass_grace()
    eth = MarketRef(yes_token_id="eth-yes", condition_id="0xeth", slug="eth")
    live.list_market(eth, yes_price=0.50)
    live.buy(eth, "YES", 5.0)

    ctx.portfolio_manager.free_up_capital(1000.0, lambda *a: None)
    ctx.portfolio_manager.free_up_capital(1000.0, lambda *a: None)  # waits for the new one

    assert sorted(o.token_id for o in ctx.ledger.sell_orders()) == ["btc-yes", "eth-yes"]
    assert len(live.resting_order_ids()) == 2
    assert stuck in live.resting_order_ids()
