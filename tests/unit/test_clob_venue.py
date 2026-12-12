"""ClobVenue: the live Venue adapter over py_clob_client + the Data API.

No network: a StubClobClient stands in for py_clob_client's ClobClient and
a stub http_get for the Data API. ClobVenue is not contract-tested against
the network (spec #12); these pin the live behaviour moved out of the
executor.
"""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from core.fees import FeeSchedule
from trading.venue import LimitOrder, MarketRef

BTC = MarketRef(yes_token_id="btc-yes", no_token_id="btc-no", condition_id="0xbtc", slug="btc-100k")


_ACCEPTED = object()


class StubClobClient:
    """Records orders; answers like the CLOB with configurable responses."""

    def __init__(self, order_response=_ACCEPTED, filled=None, balance=None, bids=((0.99, 1000.0),)):
        self.orders = []          # (token_id, price, side, size)
        self.order_types = []     # of the orders posted with one
        self.bids = bids          # (price, size)
        self.cancelled = []
        self.order_response = {"orderID": "o1"} if order_response is _ACCEPTED else order_response
        self.filled = filled or {}  # order id -> size_matched
        self.balance = balance

    def create_and_post_order(self, order):
        self.orders.append((order.token_id, order.price, order.side, order.size))
        if isinstance(self.order_response, Exception):
            raise self.order_response
        if callable(self.order_response):
            return self.order_response(order)
        return self.order_response

    def create_order(self, order):
        return order

    def post_order(self, order, order_type):
        self.order_types.append(order_type)
        return self.create_and_post_order(order)

    def get_order_book(self, token_id):
        if isinstance(self.bids, Exception):
            raise self.bids
        return SimpleNamespace(bids=[SimpleNamespace(price=str(p), size=str(s)) for p, s in self.bids])

    def get_order(self, order_id):
        value = self.filled.get(order_id, 0.0)
        if isinstance(value, Exception):
            raise value
        return {"size_matched": str(value)}

    def cancel(self, order_id):
        self.cancelled.append(order_id)
        return {"canceled": [order_id]}

    def get_balance_allowance(self, params=None):
        return {"balance": self.balance}


class _Resp:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.exceptions.HTTPError(response=self)

    def json(self):
        return self._payload


def _venue(client=None, positions_payload=None, proxy="0xabc", http_calls=None):
    from trading.clob_venue import ClobVenue

    def http_get(url, timeout=None):
        if http_calls is not None:
            http_calls.append(url)
        return _Resp(positions_payload if positions_payload is not None else [])

    return ClobVenue(client=client or StubClobClient(), proxy_address=proxy, http_get=http_get)


def _logger():
    rows = []
    return rows, lambda level, asset_type, token_id, payload: rows.append((level, asset_type, token_id, payload))


# -- buy ----------------------------------------------------------------------

def test_buy_no_posts_a_limit_buy_on_the_no_token_at_the_side_price():
    client = StubClobClient()
    venue = _venue(client)

    assert venue.buy(BTC, "NO", 3.0, price=0.6)

    # floor(3.0 / 0.6 * 100) / 100 = 5.0 shares at the NO price
    assert client.orders == [("btc-no", 0.6, "BUY", 5.0)]


def test_buy_logs_live_trade_with_the_order_response():
    client = StubClobClient(order_response={"orderID": "abc"})
    rows, log = _logger()

    assert _venue(client).buy(BTC, "YES", 2.0, price=0.4, log_func=log)

    assert rows == [("LIVE-TRADE", "Portfolio", "btc-yes", {
        "success": True, "response": {"orderID": "abc"}, "side": "YES", "price": 0.4,
    })]


def test_buy_hands_back_the_resting_order_so_it_can_be_polled_and_cancelled():
    """A live buy is a GTC limit order: accepted is not filled."""
    client = StubClobClient(order_response={"orderID": "abc"})

    order = _venue(client).buy(BTC, "NO", 3.0, price=0.6)

    assert order == LimitOrder(id="abc", token_id="btc-no")


@pytest.mark.parametrize("response", [None, {}, {"error": "insufficient_funds"}, {"errorMsg": "x", "orderID": "1"}])
def test_buy_rejected_order_reports_failure_and_logs_error(response):
    rows, log = _logger()
    client = StubClobClient(order_response=response)

    assert _venue(client).buy(BTC, "YES", 2.0, price=0.4, log_func=log) is False

    assert [r[0] for r in rows] == ["LIVE-TRADE-ERROR"]
    assert rows[0][3]["error"] == "order_rejected_or_unconfirmed"


def test_buy_raising_client_reports_failure_and_logs_error():
    rows, log = _logger()
    client = StubClobClient(order_response=RuntimeError("boom"))

    assert _venue(client).buy(BTC, "YES", 2.0, price=0.4, log_func=log) is False

    assert [r[0] for r in rows] == ["LIVE-TRADE-ERROR"]


def test_buy_without_a_price_places_nothing():
    client = StubClobClient()
    assert _venue(client).buy(BTC, "YES", 2.0) is False
    assert client.orders == []


# -- sell ---------------------------------------------------------------------

def test_sell_posts_fill_and_kill_at_the_floor_and_prices_the_fill_from_the_bids():
    client = StubClobClient(order_response={"orderID": "s1"}, filled={"s1": 10.0},
                            bids=((0.50, 100.0), (0.55, 4.0), (0.40, 100.0)))
    rows, log = _logger()

    sale = _venue(client).sell("btc-yes", 10.0, price=0.55, log_func=log, min_price=0.50)

    assert client.orders == [("btc-yes", 0.50, "SELL", 10.0)]
    assert client.order_types == ["FAK"]
    assert sale.shares == 10.0
    assert sale.price == pytest.approx((4 * 0.55 + 6 * 0.50) / 10)
    assert [r[0] for r in rows] == ["SELL"]


def test_sell_with_no_bid_at_the_floor_posts_nothing():
    client = StubClobClient(bids=((0.49, 100.0),))

    sale = _venue(client).sell("btc-yes", 10.0, price=0.55, min_price=0.50)

    assert sale.shares == 0.0
    assert client.orders == []


def test_sell_with_an_unreadable_book_still_posts_and_prices_at_the_floor():
    client = StubClobClient(order_response={"orderID": "s1"}, filled={"s1": 10.0}, bids=RuntimeError("down"))

    sale = _venue(client).sell("btc-yes", 10.0, price=0.55, min_price=0.50)

    assert (sale.shares, sale.price) == (10.0, 0.50)


@pytest.mark.parametrize("bids, best", [
    (((0.50, 100.0), (0.55, 4.0), (0.40, 100.0)), 0.55),
    ((), None),
    (RuntimeError("down"), None),
])
def test_best_bid_is_the_books_highest_bid_or_none(bids, best):
    """Same contract as tests/unit/test_venue_contract.py's best-bid tests."""
    assert _venue(StubClobClient(bids=bids)).best_bid("btc-yes") == best


@pytest.mark.parametrize("status", [RuntimeError("down"), "delayed"])
def test_sell_whose_fill_cant_be_read_hands_back_the_order(status):
    client = StubClobClient(order_response={"orderID": "s1"})

    def get_order(order_id):
        if isinstance(status, Exception):
            raise status
        return {"status": status, "size_matched": "0"}
    client.get_order = get_order

    assert _venue(client).sell("btc-yes", 10.0, price=0.55) == LimitOrder(id="s1", token_id="btc-yes")


def test_sell_rejected_order_reports_failure_and_logs_sell_error():
    rows, log = _logger()
    client = StubClobClient(order_response={"error": "no balance"})

    assert _venue(client).sell("btc-yes", 10.0, price=0.55, log_func=log) is False

    assert [r[0] for r in rows] == ["SELL-ERROR"]


# -- cash ---------------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ("12.5", 12.5),
    ("12500000", 12.5),          # micro-USDC
    ({"balance": "7"}, 7.0),
])
def test_cash_reads_collateral_balance(raw, expected):
    assert _venue(StubClobClient(balance=raw)).cash() == pytest.approx(expected)


def test_cash_is_zero_when_the_balance_fetch_fails():
    class Broken(StubClobClient):
        def get_balance_allowance(self, params=None):
            raise RuntimeError("down")

    assert _venue(Broken()).cash() == 0.0


# -- open positions -----------------------------------------------------------

def test_open_positions_reads_the_data_api_for_the_proxy_wallet():
    calls = []
    venue = _venue(positions_payload=[{
        "asset": "btc-yes", "conditionId": "0xbtc", "avgPrice": "0.40",
        "currentPrice": "0.404", "currentValue": "4.04", "size": "10", "outcome": "Yes",
    }], http_calls=calls)

    [position] = venue.open_positions()

    assert calls == ["https://data-api.polymarket.com/positions?user=0xabc"]
    assert position.token_id == "btc-yes"
    assert position.market_id == "0xbtc"
    assert position.shares == pytest.approx(10.0)
    assert position.value == pytest.approx(4.04)
    assert position.side == "Yes"
    # A 1% gain gives live_ev == pnl_ratio == 0.01.
    assert position.live_ev == pytest.approx(0.01, abs=0.001)


def test_open_positions_skips_empty_rows_and_derives_missing_fields():
    venue = _venue(positions_payload={"positions": [
        {"asset": "", "size": "5"},
        {"asset": "gone", "size": "0", "currentValue": "0"},
        {"asset": "eth-yes", "avgPrice": "0.5", "currentValue": "6", "size": "0"},
    ]})

    [position] = venue.open_positions()

    assert position.token_id == "eth-yes"
    assert position.shares == pytest.approx(12.0)   # value / avg price
    assert position.current_price == pytest.approx(0.5)


def test_open_positions_without_a_proxy_wallet_is_empty():
    calls = []
    assert _venue(proxy="", http_calls=calls).open_positions() == []
    assert calls == []


def _venue_with_http(http_get):
    from trading.clob_venue import ClobVenue
    return ClobVenue(client=StubClobClient(), proxy_address="0xabc", http_get=http_get)


def _raising(exc):
    def http_get(url, timeout=None):
        raise exc
    return http_get


@pytest.mark.parametrize("status", [404, 500, 503])
def test_open_positions_on_a_data_api_error_is_unavailable_not_empty(status):
    from trading.venue import PositionsUnavailable
    venue = _venue_with_http(lambda url, timeout=None: _Resp([], status=status))

    with pytest.raises(PositionsUnavailable):
        venue.open_positions()


@pytest.mark.parametrize("exc_name", ["Timeout", "ConnectionError"])
def test_open_positions_on_a_data_api_timeout_is_unavailable(exc_name):
    import requests
    from trading.venue import PositionsUnavailable
    venue = _venue_with_http(_raising(getattr(requests.exceptions, exc_name)("down")))

    with pytest.raises(PositionsUnavailable):
        venue.open_positions()


@pytest.mark.parametrize("payload", [ValueError("not json"), "<html>oops</html>", {"error": "x"}])
def test_open_positions_with_an_unreadable_body_is_unavailable(payload):
    from trading.venue import PositionsUnavailable

    class Body(_Resp):
        def json(self):
            if isinstance(self._payload, Exception):
                raise self._payload
            return self._payload

    venue = _venue_with_http(lambda url, timeout=None: Body(payload))

    with pytest.raises(PositionsUnavailable):
        venue.open_positions()


# -- limit orders -------------------------------------------------

def test_place_limit_buy_posts_floor_shares_at_the_limit_price():
    client = StubClobClient(order_response={"orderID": "L1"})

    order = _venue(client).place_limit_buy(MarketRef(yes_token_id="A"), "YES", 1.0, limit_price=0.3)

    assert client.orders == [("A", 0.3, "BUY", 3.33)]
    assert order == LimitOrder(id="L1", token_id="A")


def test_place_limit_buy_without_an_order_id_returns_none():
    client = StubClobClient(order_response={"error": "nope"})
    assert _venue(client).place_limit_buy(MarketRef(yes_token_id="A"), "YES", 1.0, limit_price=0.3) is None


def test_poll_limit_orders_reports_matched_size_per_order():
    client = StubClobClient(filled={"L1": 3.0, "L2": 0.0})
    venue = _venue(client)

    filled = venue.poll_limit_orders([LimitOrder(id="L1", token_id="A"), LimitOrder(id="L2", token_id="B")])

    assert filled == {"L1": 3.0, "L2": 0.0}


def test_poll_leaves_out_an_order_whose_status_cant_be_read():
    """Unknown is not "nothing filled": the engine would close a filled entry."""
    client = StubClobClient(filled={"L1": 3.0, "L2": RuntimeError("down")})
    client.get_order = (lambda real: lambda order_id: None if order_id == "L3" else real(order_id))(client.get_order)
    venue = _venue(client)

    filled = venue.poll_limit_orders([LimitOrder(id=i, token_id="A") for i in ("L1", "L2", "L3")])

    assert filled == {"L1": 3.0}


def test_poll_leaves_out_a_status_without_a_matched_size():
    client = StubClobClient()
    client.get_order = lambda order_id: {"error": "not found"}

    assert _venue(client).poll_limit_orders([LimitOrder(id="L1", token_id="A")]) == {}


def test_cancel_limit_order_cancels_on_the_clob():
    client = StubClobClient()
    assert _venue(client).cancel_limit_order(LimitOrder(id="L1", token_id="A")) is True
    assert client.cancelled == ["L1"]


def test_cancel_the_clob_did_not_cancel_reports_false():
    """The CLOB answers a cancel it refused (already matched, unknown order)
    with not_canceled rather than an error: that order wasn't pending."""
    client = StubClobClient()
    client.cancel = lambda order_id: {"canceled": [], "not_canceled": {order_id: "order already matched"}}

    assert _venue(client).cancel_limit_order(LimitOrder(id="L1", token_id="A")) is False


def test_cancel_raising_reports_false_and_logs_cancel_error():
    rows, log = _logger()
    client = StubClobClient()

    def down(order_id):
        raise RuntimeError("timeout")
    client.cancel = down

    assert _venue(client).cancel_limit_order(LimitOrder(id="L1", token_id="A"), log_func=log) is False
    assert [r[0] for r in rows] == ["CANCEL-ERROR"]


def _refusing_client(status, size_matched="3"):
    """A CLOB that refuses the cancel and then reports the order as *status*."""
    client = StubClobClient()
    client.cancel = lambda order_id: {"canceled": [], "not_canceled": {order_id: "order not found or already canceled"}}
    client.get_order = lambda order_id: {"status": status, "size_matched": size_matched}
    return client


@pytest.mark.parametrize("status", [
    "CANCELED", "CANCELED_MARKET_RESOLVED", "ORDER_STATUS_CANCELED", "EXPIRED",
])
def test_an_order_the_exchange_already_cancelled_counts_as_cancelled(status):
    venue = _venue(_refusing_client(status))

    assert venue.cancel_limit_order(LimitOrder(id="L1", token_id="A")) is True


@pytest.mark.parametrize("status", ["LIVE", "MATCHED", "INVALID", None])
def test_a_refused_cancel_of_any_other_order_reports_false(status):
    venue = _venue(_refusing_client(status))

    assert venue.cancel_limit_order(LimitOrder(id="L1", token_id="A")) is False


def test_a_refused_cancel_with_an_unreadable_status_reports_false():
    client = _refusing_client("CANCELED")

    def down(order_id):
        raise RuntimeError("down")
    client.get_order = down

    assert _venue(client).cancel_limit_order(LimitOrder(id="L1", token_id="A")) is False


def test_resolve_closed_markets_is_a_no_op_live():
    assert _venue().resolve_closed_markets(log_func=lambda *a: None) == 0


def test_live_markets_settle_on_chain_not_on_the_venue():
    """The engine records a gave-up live position as an unconfirmed expiry
    because this venue never settles one."""
    assert _venue().settles_resolutions is False


def test_live_equity_is_not_snapshotted_by_the_engine():
    assert _venue().snapshots_equity is False


def test_a_part_filled_live_order_keeps_resting():
    assert _venue().fills_and_kills is False


def test_is_named_live():
    assert _venue().name == "live"


# -- construction -------------------------------------------------------------

def test_from_config_without_keys_is_a_clear_error():
    from core.trading_config import TradingConfig
    from trading.clob_venue import ClobVenue, ClobUnavailable

    config = TradingConfig(trading_mode="live_run", private_key="", proxy_address="")
    with pytest.raises(ClobUnavailable, match="POLYMARKET_PRIVATE_KEY"):
        ClobVenue.from_config(config)


def test_from_config_failing_to_derive_credentials_is_a_clear_error(monkeypatch):
    from core.trading_config import TradingConfig
    import trading.clob_venue as clob_venue

    class NoCreds:
        def __init__(self, **kwargs):
            pass

        def create_or_derive_api_creds(self):
            raise RuntimeError("401")

    monkeypatch.setattr(clob_venue, "ClobClient", NoCreds)
    monkeypatch.setattr(clob_venue, "CLOB_IMPORT_OK", True)
    config = TradingConfig(trading_mode="live_run", private_key="0xkey", proxy_address="0xabc")

    with pytest.raises(clob_venue.ClobUnavailable, match="credentials"):
        clob_venue.ClobVenue.from_config(config)


@pytest.mark.parametrize("schedule, fee", [
    (FeeSchedule(0.0), 0.0),
    (FeeSchedule(0.05), 1.25),
    (None, 0.75),  # unknown: rate 0.03 assumed
])
def test_fill_fee_applies_the_markets_fee_schedule_to_the_filled_shares(schedule, fee):
    venue = _venue(StubClobClient())

    order = venue.place_limit_buy(replace(BTC, fee_schedule=schedule), "YES", 50.0, limit_price=0.50)

    assert venue.fill_fee(order, 100.0) == pytest.approx(fee)
