"""Shared Venue contract: FakeVenue and PaperVenue (real pm_trader in a temp
dir, stubbed market data) must behave the same through the Venue port.

If FakeVenue passes something PaperVenue fails, the fake is lying -- fix
the fake, not the test.
"""

from dataclasses import replace

import pytest

from core.fees import FeeSchedule
from trading.venue import MarketRef

START_CASH = 1000.0

BTC = MarketRef(yes_token_id="btc-yes", no_token_id="btc-no", condition_id="0xbtc", slug="btc-100k",
                fee_schedule=FeeSchedule(0.0))
ETH = MarketRef(yes_token_id="eth-yes", no_token_id="eth-no", condition_id="0xeth", slug="eth-5k",
                fee_schedule=FeeSchedule(0.0))


@pytest.fixture(params=["fake", "paper"])
def venue_and_exchange(request, tmp_path):
    if request.param == "fake":
        from trading.fake_venue import FakeVenue

        venue = FakeVenue(cash=START_CASH)
        return venue, venue
    pytest.importorskip("pm_trader")
    from tests.venue_harness import make_paper_venue

    return make_paper_venue(tmp_path / "paper_trading", START_CASH)


def _position(venue, token_id):
    matches = [p for p in venue.open_positions() if p.token_id == token_id]
    return matches[0] if matches else None


def test_starts_with_configured_cash_and_no_positions(venue_and_exchange):
    venue, _ = venue_and_exchange
    assert venue.cash() == pytest.approx(START_CASH)
    assert venue.open_positions() == []


def test_buy_yes_spends_cash_and_opens_yes_position(venue_and_exchange):
    venue, exchange = venue_and_exchange
    exchange.list_market(BTC, yes_price=0.40)
    assert venue.open_positions() == []  # read before the buy, too

    assert venue.buy(BTC, "YES", 20.0) is True

    assert venue.cash() == pytest.approx(980.0)
    position = _position(venue, "btc-yes")
    assert position is not None
    assert position.side == "YES"
    assert position.shares == pytest.approx(50.0)
    assert position.initial_price == pytest.approx(0.40)


def test_buy_no_trades_the_no_token_at_the_no_price(venue_and_exchange):
    venue, exchange = venue_and_exchange
    exchange.list_market(BTC, yes_price=0.40)

    assert venue.buy(BTC, "NO", 30.0) is True

    assert _position(venue, "btc-yes") is None
    position = _position(venue, "btc-no")
    assert position is not None
    assert position.side == "NO"
    assert position.shares == pytest.approx(50.0)  # $30 at $0.60
    assert position.initial_price == pytest.approx(0.60)


def test_buy_beyond_cash_is_refused_and_spends_nothing(venue_and_exchange):
    venue, exchange = venue_and_exchange
    exchange.list_market(BTC, yes_price=0.40)

    assert venue.buy(BTC, "YES", START_CASH + 1.0) is False

    assert venue.cash() == pytest.approx(START_CASH)
    assert venue.open_positions() == []


def test_buy_in_unknown_market_is_refused(venue_and_exchange):
    venue, _ = venue_and_exchange
    assert venue.buy(ETH, "YES", 10.0) is False
    assert venue.cash() == pytest.approx(START_CASH)


def test_sell_closes_position_immediately_and_credits_cash(venue_and_exchange):
    """Phantom-sell regression (6a06f35): after a sale lands, the very next
    open_positions() read must not still show the position, or exit logic
    sells it again on the next tick."""
    venue, exchange = venue_and_exchange
    exchange.list_market(BTC, yes_price=0.40)
    venue.buy(BTC, "YES", 20.0)
    assert _position(venue, "btc-yes") is not None  # prime any position cache
    exchange.set_price(BTC, "YES", 0.50)

    assert venue.sell("btc-yes", 50.0).shares == pytest.approx(50.0)

    assert _position(venue, "btc-yes") is None
    assert venue.cash() == pytest.approx(980.0 + 25.0)


def test_sell_of_unheld_token_fails_without_crediting_cash(venue_and_exchange):
    """Phantom-sell regression (6a06f35): a sale that never lands must say so."""
    venue, exchange = venue_and_exchange
    exchange.list_market(BTC, yes_price=0.40)

    assert venue.sell("btc-yes", 10.0) is False
    assert venue.sell("never-seen-token", 10.0) is False
    assert venue.cash() == pytest.approx(START_CASH)


def test_repeated_sell_of_closed_position_fails(venue_and_exchange):
    """Phantom-sell regression (6a06f35): selling the same position twice
    must not report two sales."""
    venue, exchange = venue_and_exchange
    exchange.list_market(BTC, yes_price=0.40)
    venue.buy(BTC, "YES", 20.0)

    assert venue.sell("btc-yes", 50.0).shares == pytest.approx(50.0)
    cash_after_first = venue.cash()
    assert venue.sell("btc-yes", 50.0) is False
    assert venue.cash() == pytest.approx(cash_after_first)


def test_partial_sell_keeps_the_rest(venue_and_exchange):
    venue, exchange = venue_and_exchange
    exchange.list_market(BTC, yes_price=0.40)
    venue.buy(BTC, "NO", 30.0)

    assert venue.sell("btc-no", 20.0).shares == pytest.approx(20.0)

    assert _position(venue, "btc-no").shares == pytest.approx(30.0)


def test_limit_buy_at_or_above_market_fills_on_poll(venue_and_exchange):
    venue, exchange = venue_and_exchange
    exchange.list_market(BTC, yes_price=0.40)

    order = venue.place_limit_buy(BTC, "YES", 20.0, limit_price=0.40)
    assert order is not None
    assert order.token_id == "btc-yes"

    fills = venue.poll_limit_orders([order])

    assert fills[order.id] == pytest.approx(50.0)
    assert _position(venue, "btc-yes").shares == pytest.approx(50.0)
    assert venue.cash() == pytest.approx(980.0)


def test_limit_buy_below_market_rests_and_can_be_cancelled(venue_and_exchange):
    venue, exchange = venue_and_exchange
    exchange.list_market(BTC, yes_price=0.40)

    order = venue.place_limit_buy(BTC, "NO", 20.0, limit_price=0.50)  # NO trades at 0.60
    assert order.token_id == "btc-no"

    assert venue.poll_limit_orders([order])[order.id] == 0.0
    assert venue.cancel_limit_order(order) is True
    assert venue.cancel_limit_order(order) is False  # no longer pending

    exchange.set_price(BTC, "NO", 0.45)
    assert venue.poll_limit_orders([order])[order.id] == 0.0  # cancelled orders never fill
    assert venue.cash() == pytest.approx(START_CASH)


def test_limit_buy_fills_once_the_price_comes_in(venue_and_exchange):
    venue, exchange = venue_and_exchange
    exchange.list_market(BTC, yes_price=0.40)
    order = venue.place_limit_buy(BTC, "YES", 10.0, limit_price=0.25)
    assert venue.poll_limit_orders([order])[order.id] == 0.0

    exchange.set_price(BTC, "YES", 0.25)

    assert venue.poll_limit_orders([order])[order.id] == pytest.approx(40.0)


def test_resolution_pays_winners_and_closes_positions(venue_and_exchange):
    venue, exchange = venue_and_exchange
    exchange.list_market(BTC, yes_price=0.40)
    exchange.list_market(ETH, yes_price=0.50)
    venue.buy(BTC, "YES", 20.0)  # 50 shares, wins
    venue.buy(ETH, "YES", 10.0)  # 20 shares, loses
    assert len(venue.open_positions()) == 2
    exchange.close_market(BTC, "YES")
    exchange.close_market(ETH, "NO")
    rows = []

    resolved = venue.resolve_closed_markets(log_func=lambda *row: rows.append(row))

    assert resolved == 2
    assert venue.open_positions() == []
    assert venue.cash() == pytest.approx(START_CASH - 30.0 + 50.0)
    expired = {token: payload for level, _asset, token, payload in rows if level == "EXPIRED"}
    assert expired["btc-yes"]["price"] == pytest.approx(1.0)
    assert expired["btc-yes"]["shares"] == pytest.approx(50.0)
    assert expired["btc-yes"]["initial_price"] == pytest.approx(0.40)
    assert expired["btc-yes"]["side"] == "YES"
    assert expired["btc-yes"]["sold"] is True
    assert expired["eth-yes"]["price"] == pytest.approx(0.0)


def test_a_simulated_venue_settles_resolved_markets_itself(venue_and_exchange):
    """Paper venues pay out a resolved market (the test above), so the
    engine never records a gave-up position there as an expiry of its own."""
    venue, _ = venue_and_exchange
    assert venue.settles_resolutions is True


def test_a_simulated_venue_has_its_equity_snapshotted_by_the_engine(venue_and_exchange):
    """Nothing outside the engine records a paper account's equity curve."""
    venue, _ = venue_and_exchange
    assert venue.snapshots_equity is True


def test_a_simulated_limit_order_closes_on_its_first_fill(venue_and_exchange):
    """fills_and_kills: nothing is left resting once an order has filled."""
    venue, exchange = venue_and_exchange
    exchange.list_market(BTC, yes_price=0.40)
    order = venue.place_limit_buy(BTC, "YES", 20.0, limit_price=0.40)
    venue.poll_limit_orders([order])

    assert venue.fills_and_kills is True
    assert venue.cancel_limit_order(order) is False


def test_resolution_leaves_open_markets_alone(venue_and_exchange):
    venue, exchange = venue_and_exchange
    exchange.list_market(BTC, yes_price=0.40)
    venue.buy(BTC, "YES", 20.0)

    assert venue.resolve_closed_markets() == 0
    assert _position(venue, "btc-yes") is not None


def test_resolution_reports_each_settled_position_to_on_resolved(venue_and_exchange):
    """on_resolved is how the engine records a resolution in the Ledger."""
    venue, exchange = venue_and_exchange
    exchange.list_market(BTC, yes_price=0.40)
    venue.buy(BTC, "NO", 30.0)  # 50 NO shares at 0.60
    exchange.close_market(BTC, "NO")
    resolved = []

    venue.resolve_closed_markets(on_resolved=resolved.append)

    assert len(resolved) == 1
    record = resolved[0]
    assert record["token_id"] == "btc-no"
    assert record["shares"] == pytest.approx(50.0)
    assert record["payout_price"] == pytest.approx(1.0)
    assert record["entry_price"] == pytest.approx(0.60)
    assert record["side"] == "NO"
    assert record["market_name"]


def test_on_resolved_failure_does_not_stop_resolution(venue_and_exchange):
    venue, exchange = venue_and_exchange
    exchange.list_market(BTC, yes_price=0.40)
    venue.buy(BTC, "YES", 20.0)
    exchange.close_market(BTC, "YES")

    def boom(record):
        raise RuntimeError("ledger down")

    assert venue.resolve_closed_markets(on_resolved=boom) == 1
    assert venue.open_positions() == []


# -- positions unavailable ------------------------------------------------------
# "I can't read my positions" must never look like "I hold nothing": the
# engine would close real holdings as unfilled.

def test_positions_that_cannot_be_read_are_unavailable_not_empty(venue_and_exchange):
    from trading.venue import PositionsUnavailable

    venue, exchange = venue_and_exchange
    exchange.list_market(BTC, yes_price=0.40)
    venue.buy(BTC, "YES", 20.0)
    exchange.fail_position_reads()

    with pytest.raises(PositionsUnavailable):
        venue.open_positions()

    exchange.restore_position_reads()
    assert _position(venue, "btc-yes").shares == pytest.approx(50.0)


def test_unavailable_positions_never_hide_a_holding_behind_an_empty_read(venue_and_exchange):
    """Nothing held and the read fails: still unavailable, not []."""
    from trading.venue import PositionsUnavailable

    venue, exchange = venue_and_exchange
    exchange.fail_position_reads()

    with pytest.raises(PositionsUnavailable):
        venue.open_positions()


# -- fees -----------------------------------------------------------------------
# shares x rate x p x (1 - p): at p = 0.50 and rate 0.05, 100 shares cost $1.25.

def _charging(rate):
    return replace(BTC, fee_schedule=None if rate is None else FeeSchedule(rate))


@pytest.mark.parametrize("rate, fee", [(0.0, 0.0), (0.05, 1.25), (None, 0.75)])  # None: 0.03 assumed
def test_buy_and_sale_each_pay_the_markets_fee_out_of_cash(venue_and_exchange, rate, fee):
    venue, exchange = venue_and_exchange
    market = _charging(rate)
    exchange.list_market(market, yes_price=0.50)

    assert venue.buy(market, "YES", 50.0) is True
    assert venue.cash() == pytest.approx(START_CASH - 50.0 - fee)

    assert venue.sell("btc-yes", 100.0).shares == pytest.approx(100.0)
    assert venue.cash() == pytest.approx(START_CASH - 2 * fee)


def test_a_buy_whose_fee_does_not_fit_in_cash_is_refused(venue_and_exchange):
    venue, exchange = venue_and_exchange
    market = _charging(0.05)
    exchange.list_market(market, yes_price=0.50)

    assert venue.buy(market, "YES", START_CASH) is False

    assert venue.cash() == pytest.approx(START_CASH)


@pytest.mark.parametrize("rate, fee", [(0.0, 0.0), (0.05, 1.25), (None, 0.75)])
def test_a_limit_fill_pays_the_fee_and_reports_it(venue_and_exchange, rate, fee):
    venue, exchange = venue_and_exchange
    market = _charging(rate)
    exchange.list_market(market, yes_price=0.50)

    order = venue.place_limit_buy(market, "YES", 50.0, limit_price=0.50)
    shares = venue.poll_limit_orders([order])[order.id]

    assert shares == pytest.approx(100.0)
    assert venue.fill_fee(order, shares) == pytest.approx(fee)
    assert venue.cash() == pytest.approx(START_CASH - 50.0 - fee)


def test_a_limit_buy_whose_fee_does_not_fit_in_cash_does_not_fill(venue_and_exchange):
    venue, exchange = venue_and_exchange
    market = _charging(0.05)
    exchange.list_market(market, yes_price=0.50)

    order = venue.place_limit_buy(market, "YES", START_CASH, limit_price=0.50)
    if order is not None:
        venue.poll_limit_orders([order])

    assert venue.cash() == pytest.approx(START_CASH)
    assert venue.open_positions() == []


# -- best bid -------------------------------------------------------------------
# Exits are judged on the price a held token could be sold at: its best bid.

def test_best_bid_is_the_held_tokens_highest_bid(venue_and_exchange):
    venue, exchange = venue_and_exchange
    exchange.list_market(BTC, yes_price=0.40)
    venue.buy(BTC, "NO", 30.0)  # NO trades at 0.60

    exchange.set_bid(BTC, "NO", 0.55)

    assert venue.best_bid("btc-no") == pytest.approx(0.55)


def test_best_bid_is_none_when_the_book_has_no_bid(venue_and_exchange):
    venue, exchange = venue_and_exchange
    exchange.list_market(BTC, yes_price=0.40)
    venue.buy(BTC, "YES", 20.0)

    exchange.set_bid(BTC, "YES", None)

    assert venue.best_bid("btc-yes") is None


def test_best_bid_of_an_unknown_token_is_none(venue_and_exchange):
    venue, _ = venue_and_exchange
    assert venue.best_bid("never-seen-token") is None


def test_a_sale_fills_at_the_bid_not_the_mark(venue_and_exchange):
    venue, exchange = venue_and_exchange
    exchange.list_market(BTC, yes_price=0.40)
    venue.buy(BTC, "YES", 20.0)  # 50 shares
    exchange.set_bid(BTC, "YES", 0.30)

    assert venue.sell("btc-yes", 50.0).shares == pytest.approx(50.0)

    assert venue.cash() == pytest.approx(980.0 + 15.0)


def test_a_sale_never_goes_below_its_floor(venue_and_exchange):
    venue, exchange = venue_and_exchange
    exchange.list_market(BTC, yes_price=0.50)
    venue.buy(BTC, "YES", 25.0)

    assert venue.sell("btc-yes", 50.0, price=0.60, min_price=0.55).shares == 0.0
    assert [p.shares for p in venue.open_positions()] == [pytest.approx(50.0)]

    assert venue.sell("btc-yes", 50.0, price=0.52, min_price=0.50).shares == pytest.approx(50.0)
