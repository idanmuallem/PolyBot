"""A live sell is fill-and-kill down to a floor, and only what sold is a sale
(#56, #59).

One engine tick at a time on a FakeVenue standing in for the CLOB, with a
real Ledger.
"""
from datetime import datetime, timedelta, timezone

import pytest

import store.writer as sw
from tests.tick_harness import levels, live_fake, make_tick_pipeline
from trading.fake_venue import FakeVenue
from trading.gate import MAX_EXIT_ATTEMPTS
from trading.sell_orders import SELL_STUCK_AFTER, floor_price
from trading.venue import MarketRef

BTC = MarketRef(yes_token_id="btc-yes", no_token_id="btc-no", condition_id="0xbtc", slug="btc-100k")


def _engine(tmp_path, live):
    pipeline, ctx, rows = make_tick_pipeline(tmp_path, paper=FakeVenue(), live=live, active="live")
    sw.write_live_trading_requested(ctx.db_path, True)
    return pipeline, ctx, rows


def _holding_10_shares_in_profit(tmp_path):
    live = live_fake(cash=100.0)
    pipeline, ctx, rows = _engine(tmp_path, live)
    live.list_market(BTC, yes_price=0.40)
    live.buy(BTC, "YES", 4.0)
    ctx.ledger.record_entry(token_id="btc-yes", condition_id="0xbtc", side="YES", shares=10.0,
                            price=0.40, venue="live", strategy="crypto")
    live.set_price(BTC, "YES", 0.80)  # far past take-profit
    return pipeline, ctx, rows, live


def _sales(ctx):
    return [t for t in ctx.ledger.transactions() if t["kind"] == "SELL"]


def _held(ctx):
    return [h.shares for h in ctx.ledger.open_positions(venue="live")]


class _SeenAbove(FakeVenue):
    """Positions are marked, and their best bid read, at *seen*, above what
    anyone bids by the time the sale arrives (the book moved in between)."""
    seen = 0.80

    def open_positions(self):
        positions = super().open_positions()
        for p in positions:
            p.current_price = self.seen
        return positions

    def best_bid(self, token_id):
        return self.seen if super().best_bid(token_id) is not None else None


@pytest.mark.parametrize("reason, floor", [("STOP-LOSS", 0.45), ("TAKE-PROFIT", 0.48)])
def test_the_floor_is_wider_for_a_stop_loss(reason, floor):
    assert floor_price(0.50, reason) == floor


@pytest.mark.asyncio
async def test_a_filled_sale_is_recorded_at_the_price_it_got(tmp_path):
    pipeline, ctx, _, _ = _holding_10_shares_in_profit(tmp_path)

    await pipeline.tick()

    assert [(s["shares"], s["price"], s["reason"]) for s in _sales(ctx)] == [(10.0, 0.80, "TAKE-PROFIT")]
    assert _held(ctx) == []


@pytest.mark.asyncio
async def test_a_partly_filled_sale_records_only_what_sold(tmp_path):
    pipeline, ctx, _, live = _holding_10_shares_in_profit(tmp_path)
    live.limit_depth(BTC, "YES", 4.0)

    await pipeline.tick()

    assert [s["shares"] for s in _sales(ctx)] == [4.0]
    assert _held(ctx) == [6.0]
    assert live.resting_order_ids() == []


@pytest.mark.asyncio
async def test_no_bid_at_the_floor_is_not_a_sale_nor_a_step_to_giving_up(tmp_path):
    pipeline, ctx, rows, live = _holding_10_shares_in_profit(tmp_path)
    live.__class__ = _SeenAbove
    live.set_price(BTC, "YES", 0.60)

    for _ in range(MAX_EXIT_ATTEMPTS + 1):
        await pipeline.tick()

    assert _sales(ctx) == []
    assert _held(ctx) == [10.0]
    assert "EXPIRED" not in levels(rows)

    live.set_price(BTC, "YES", 0.79)  # a bid inside the floor
    await pipeline.tick()
    assert [s["price"] for s in _sales(ctx)] == [0.79]


@pytest.mark.asyncio
async def test_an_unread_fill_is_followed_not_resold_and_survives_a_restart(tmp_path):
    pipeline, ctx, rows, live = _holding_10_shares_in_profit(tmp_path)
    live.limit_depth(BTC, "YES", 3.0)
    live.fail_order_reads()

    await pipeline.tick()
    await pipeline.tick()

    assert _sales(ctx) == []
    assert _held(ctx) == [10.0]
    assert len(live.fills) == 2  # the buy and one sale, not one per tick
    assert "RECONCILE-DRIFT" not in levels(rows)

    live.restore_order_reads()
    live.limit_depth(BTC, "YES", 0.0)  # nothing more to take
    restarted, ctx, _ = _engine(tmp_path, live)
    await restarted.tick()

    assert [s["shares"] for s in _sales(ctx)] == [3.0]
    assert _held(ctx) == [7.0]
    assert ctx.ledger.sell_orders() == []


@pytest.mark.asyncio
async def test_an_unread_live_sale_is_followed_after_switching_to_paper(tmp_path):
    pipeline, ctx, _, live = _holding_10_shares_in_profit(tmp_path)
    live.fail_order_reads()
    await pipeline.tick()

    sw.write_live_trading_requested(ctx.db_path, False)
    live.restore_order_reads()
    await pipeline.tick()

    assert ctx.ledger.sell_orders() == []
    assert [s["venue"] for s in _sales(ctx)] == ["live"]


def test_raising_cash_waits_for_an_unread_sale(tmp_path):
    pipeline, ctx, _, live = _holding_10_shares_in_profit(tmp_path)
    eth = MarketRef(yes_token_id="eth-yes", condition_id="0xeth", slug="eth")
    live.list_market(eth, yes_price=0.50)
    live.buy(eth, "YES", 5.0)
    ctx.ledger.record_entry(token_id="eth-yes", condition_id="0xeth", side="YES", shares=10.0,
                            price=0.50, venue="live", strategy="crypto", post_prob=0.50)
    live.fail_order_reads()
    pipeline.venue = live

    assert ctx.portfolio_manager.free_up_capital(1000.0, 1.0, lambda *a: None) is False
    assert ctx.portfolio_manager.free_up_capital(1000.0, 1.0, lambda *a: None) is False

    assert len([f for f in live.fills if f[0] == "sell"]) == 1


@pytest.mark.asyncio
async def test_a_stuck_sale_does_not_block_raising_cash_elsewhere(tmp_path):
    now = [datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)]
    live = live_fake(cash=100.0)
    pipeline, ctx, _ = make_tick_pipeline(
        tmp_path, paper=FakeVenue(), live=live, active="live", clock=lambda: now[0],
    )
    sw.write_live_trading_requested(ctx.db_path, True)
    live.list_market(BTC, yes_price=0.40)
    live.buy(BTC, "YES", 4.0)
    ctx.ledger.record_entry(token_id="btc-yes", condition_id="0xbtc", side="YES", shares=10.0,
                            price=0.40, venue="live", strategy="crypto")
    live.set_price(BTC, "YES", 0.80)
    live.fail_order_reads()
    await pipeline.tick()  # sells BTC; the fill can't be read

    now[0] += SELL_STUCK_AFTER + timedelta(seconds=1)
    eth = MarketRef(yes_token_id="eth-yes", condition_id="0xeth", slug="eth")
    live.list_market(eth, yes_price=0.50)
    live.buy(eth, "YES", 5.0)
    ctx.ledger.record_entry(token_id="eth-yes", condition_id="0xeth", side="YES", shares=10.0,
                            price=0.50, venue="live", strategy="crypto", post_prob=0.50)
    ctx.portfolio_manager.free_up_capital(1000.0, 1.0, lambda *a: None)

    # Both are followed: the stuck one was not given up on.
    assert sorted(o.token_id for o in ctx.ledger.sell_orders()) == ["btc-yes", "eth-yes"]
