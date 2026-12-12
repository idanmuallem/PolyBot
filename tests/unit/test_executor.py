
import pytest

from core.models import MarketData
from core.trading_config import TradingConfig


def _dry_config(**overrides):
    defaults = dict(
        trading_mode="dry_run",
        min_ev=0.30,
        max_daily_trades=10,
        # Per-strategy trade caps default to 50 each (core/trading_config.py);
        # pin the crypto strategy's cap to max_daily_trades here so the
        # executor's (crypto) entries below, whose daily caps the Account
        # enforces per strategy, see one ceiling.
        crypto_max_daily_trades=10,
        bankroll_usd=1000.0,
        daily_limit_usd=15.0,
        max_bet_size_usd=3.0,
        private_key="",
        proxy_address="",
    )
    defaults.update(overrides)
    return TradingConfig(**defaults)


def _make_executor(venue=None, **config_overrides):
    """A TradeExecutor with a controlled TradingConfig, trading on *venue*
    (default: a FakeVenue with tok1/tok1_no listed at 0.50)."""
    from trading.executor import TradeExecutor
    return TradeExecutor(config=_dry_config(**config_overrides), venue=venue or _listed_venue())


def _listed_venue(market_ref=None, yes_price=0.50, cash=1000.0):
    """A FakeVenue with tok1/tok1_no (see _valid_market) tradeable."""
    from trading.fake_venue import FakeVenue
    from trading.venue import MarketRef
    venue = FakeVenue(cash=cash)
    venue.list_market(market_ref or MarketRef(yes_token_id="tok1", no_token_id="tok1_no"), yes_price)
    return venue


def _valid_market():
    return MarketData(
        market_id="tok1",
        asset_type="Crypto::BTCUSDT",
        strike_price=100_000.0,
        question="Will BTC exceed $100,000?",
        market_name="BTC test market",
        initial_price=0.50,
        volume=500_000.0,
        no_market_id="tok1_no",
    )


# ── Bug #1 regression: NameError on position_size ────────────────────────────

def test_no_name_error_on_auto_trade_log():
    """After the fix, evaluate_and_execute must not raise NameError."""
    executor = _make_executor(min_ev=0.10)
    market = _valid_market()
    log_calls = []

    result = executor.evaluate_and_execute(
        market=market,
        fair_value=0.75,
        ev=0.50,
        current_poly_price=0.50,
        bet_amount_usd=2.0,
        side="YES",
        log_func=lambda level, *a, **kw: log_calls.append(level),
    )

    assert result
    assert "AUTO-TRADE" in log_calls
    assert "DRY-RUN" in log_calls


# ── Bug #2 regression: EV threshold boundary ─────────────────────────────────

def test_ev_at_threshold_is_allowed():
    """After fix (strict <), ev == min_ev should NOT be rejected."""
    executor = _make_executor(min_ev=0.30)
    market = _valid_market()

    result = executor.evaluate_and_execute(
        market=market,
        fair_value=0.65,
        ev=0.30,  # exactly at threshold
        current_poly_price=0.50,
        bet_amount_usd=2.0,
        side="YES",
        log_func=lambda *a, **kw: None,
    )
    assert result


def test_ev_below_threshold_is_rejected():
    executor = _make_executor(min_ev=0.30)
    market = _valid_market()

    result = executor.evaluate_and_execute(
        market=market,
        fair_value=0.60,
        ev=0.29,
        current_poly_price=0.50,
        bet_amount_usd=2.0,
        side="YES",
        log_func=lambda *a, **kw: None,
    )
    assert result is None


# ── Price bounds ──────────────────────────────────────────────────────────────

def test_price_below_floor_rejected():
    executor = _make_executor()
    market = _valid_market()

    log_calls = []
    result = executor.evaluate_and_execute(
        market=market,
        fair_value=0.50,
        ev=0.50,
        current_poly_price=0.20,  # below PRICE_FLOOR=0.30
        bet_amount_usd=2.0,
        side="YES",
        log_func=lambda level, *a, **kw: log_calls.append(level),
    )
    assert result is None
    assert "EXECUTION" in log_calls


def test_price_above_ceiling_rejected():
    executor = _make_executor()
    market = _valid_market()

    log_calls = []
    result = executor.evaluate_and_execute(
        market=market,
        fair_value=0.90,
        ev=0.50,
        current_poly_price=0.90,  # above PRICE_CEILING=0.80
        bet_amount_usd=2.0,
        side="YES",
        log_func=lambda level, *a, **kw: log_calls.append(level),
    )
    assert result is None
    assert "EXECUTION" in log_calls


def test_no_side_flips_price_to_complement():
    """For a NO trade, execution_price = 1 - price_yes."""
    executor = _make_executor()
    market = _valid_market()

    log_calls = []
    # price_yes=0.82 → execution_price_no = 1-0.82 = 0.18 < PRICE_FLOOR → rejected
    result = executor.evaluate_and_execute(
        market=market,
        fair_value=0.20,
        ev=0.50,
        current_poly_price=0.82,
        bet_amount_usd=2.0,
        side="NO",
        log_func=lambda level, *a, **kw: log_calls.append(level),
    )
    assert result is None


def test_no_side_uses_no_token_id():
    """When side=NO and no_market_id is set, the NO token is used in the log."""
    executor = _make_executor()
    market = _valid_market()  # has no_market_id="tok1_no"

    log_calls = []
    # price_yes=0.50 → execution_price_no=0.50 (in bounds)
    executor.evaluate_and_execute(
        market=market,
        fair_value=0.40,
        ev=0.50,
        current_poly_price=0.50,
        bet_amount_usd=2.0,
        side="NO",
        log_func=lambda level, asset, token, *a, **kw: log_calls.append((level, token)),
    )
    dry_run_entries = [(level, t) for level, t in log_calls if level == "DRY-RUN"]
    assert dry_run_entries, "DRY-RUN log not found"
    assert dry_run_entries[0][1] == "tok1_no"


# ── Dry-run mode ──────────────────────────────────────────────────────────────

def test_dry_run_returns_true_and_logs():
    executor = _make_executor()
    market = _valid_market()
    log_calls = []

    result = executor.evaluate_and_execute(
        market=market,
        fair_value=0.75,
        ev=0.50,
        current_poly_price=0.50,
        bet_amount_usd=2.0,
        side="YES",
        log_func=lambda level, *a, **kw: log_calls.append(level),
    )
    assert result
    assert "DRY-RUN" in log_calls


# ── Construction ──────────────────────────────────────────────────────────────

def test_executor_constructs_without_pm_trader_or_filesystem(tmp_path, monkeypatch):
    """The executor never builds a paper venue itself: constructing one in
    dry-run must not import pm_trader or write anything to disk."""
    import sys
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TRADES_DB_PATH", str(tmp_path / "trades.db"))
    monkeypatch.setitem(sys.modules, "pm_trader", None)
    monkeypatch.setitem(sys.modules, "pm_trader.engine", None)

    from trading.fake_venue import FakeVenue
    venue = FakeVenue()
    executor = _make_executor(venue=venue)

    assert executor.venue is venue
    assert list(tmp_path.iterdir()) == []


# ── Dry-run reads cash and positions from the Venue ───────────────────────────

def test_get_balance_dry_run_reads_venue_cash():
    venue = _listed_venue(cash=640.0)
    assert _make_executor(venue=venue, paper_balance_usd=500.0).get_balance() == 640.0


def test_get_open_positions_dry_run_reads_venue_positions():
    from trading.venue import MarketRef
    venue = _listed_venue(yes_price=0.40)
    venue.buy(MarketRef(yes_token_id="tok1", no_token_id="tok1_no"), "NO", 6.0)

    positions = _make_executor(venue=venue).get_open_positions()

    assert [(p.token_id, p.side) for p in positions] == [("tok1_no", "NO")]


# ── Dry-run buys go through the Venue ─────────────────────────────────────────

def _evaluate(executor, side="YES", price=0.50, bet=2.0, log_calls=None):
    sink = log_calls if log_calls is not None else []
    return executor.evaluate_and_execute(
        market=_valid_market(),
        fair_value=0.75,
        ev=0.50,
        current_poly_price=price,
        bet_amount_usd=bet,
        side=side,
        log_func=lambda level, *a, **kw: sink.append(level),
    )


def test_dry_run_yes_buy_fills_on_the_venue():
    venue = _listed_venue(yes_price=0.50)
    executor = _make_executor(venue=venue)

    assert _evaluate(executor, side="YES", bet=2.0)

    assert venue.fills == [("buy", "tok1", pytest.approx(4.0), 2.0)]


def test_dry_run_no_buy_trades_the_no_token_through_the_venue():
    """YES->NO translation happens behind the port: the executor passes the
    market and side; the NO token is what gets bought."""
    venue = _listed_venue(yes_price=0.40)
    executor = _make_executor(venue=venue)
    log_rows = []

    result = executor.evaluate_and_execute(
        market=_valid_market(), fair_value=0.30, ev=0.50, current_poly_price=0.40,
        bet_amount_usd=3.0, side="NO",
        log_func=lambda level, asset, token, payload: log_rows.append((level, token, payload)),
    )

    assert result
    assert venue.fills == [("buy", "tok1_no", pytest.approx(5.0), 3.0)]
    dry_run = [(token, payload) for level, token, payload in log_rows if level == "DRY-RUN"]
    assert dry_run[0][0] == "tok1_no"
    assert dry_run[0][1]["price"] == pytest.approx(0.60)


def test_dry_run_buy_the_venue_refuses_is_not_reported_as_success():
    """Phantom-trade regression (6a06f35): a fill that never landed must not
    count as a trade -- callers spend budget and trade count on True."""
    from trading.fake_venue import FakeVenue
    executor = _make_executor(venue=FakeVenue(cash=1000.0))  # tok1 not listed: unfillable
    log_calls = []

    assert _evaluate(executor, log_calls=log_calls) is None
    assert "DRY-RUN" in log_calls  # the attempt itself isn't hidden


class _ExplodingVenue:
    name = "paper"

    def buy(self, *a, **kw):
        raise RuntimeError("Engine exploded")

    def sell(self, *a, **kw):
        raise RuntimeError("Engine exploded")


def test_dry_run_venue_raising_on_buy_does_not_raise_but_reports_failure():
    executor = _make_executor(venue=_ExplodingVenue())
    assert _evaluate(executor) is None


# ── Dry-run sells go through the Venue ────────────────────────────────────────

def test_dry_run_sell_closes_the_venue_position():
    from trading.venue import MarketRef
    venue = _listed_venue(yes_price=0.50)
    venue.buy(MarketRef(yes_token_id="tok1", no_token_id="tok1_no"), "YES", 5.0)
    executor = _make_executor(venue=venue)

    assert executor.sell_position("tok1", 10.0, 0.50, log_func=lambda *a, **kw: None).shares == 10.0
    assert executor.get_open_positions() == []


def test_dry_run_sell_the_venue_refuses_is_not_reported_as_success():
    """Phantom-sell regression (6a06f35): PortfolioManager credits cash and
    treats the position as closed on True alone, so a sale that never
    landed must report False -- every tick, not just the first."""
    venue = _listed_venue()
    executor = _make_executor(venue=venue)
    log_calls = []

    for _ in range(3):
        result = executor.sell_position(
            token_id="stuck_tok", shares=1000.0, price=0.0005,
            log_func=lambda level, *a, **kw: log_calls.append(level),
        )
        assert result is False
    assert log_calls.count("DRY-RUN-SELL") == 3  # attempts still logged
    assert venue.cash() == 1000.0


def test_dry_run_venue_raising_on_sell_is_not_reported_as_success():
    executor = _make_executor(venue=_ExplodingVenue())
    assert executor.sell_position("stuck_tok", 1000.0, 0.0005, log_func=lambda *a, **kw: None) is False


# ── Live buys and sells go through the ClobVenue ─────────────────────────────

def _live_executor(filled_by_token: dict):
    """A TradeExecutor on a ClobVenue over a stub CLOB client: each order id
    is order_<token>, and get_order reports filled_by_token."""
    from tests.unit.test_clob_venue import StubClobClient
    from trading.clob_venue import ClobVenue
    client = StubClobClient(
        order_response=lambda order: {"orderID": f"order_{order.token_id}"},
        filled={f"order_{token}": shares for token, shares in filled_by_token.items()},
    )
    executor = _make_executor(
        venue=ClobVenue(client=client, proxy_address="0xabc", http_get=None),
        trading_mode="live_run",
    )
    return executor, client


def test_live_buy_posts_the_order_and_logs_live_trade_under_the_market_asset_type():
    executor, client = _live_executor({})
    rows = []

    result = executor.evaluate_and_execute(
        market=_valid_market(), fair_value=0.30, ev=0.50, current_poly_price=0.40,
        bet_amount_usd=3.0, side="NO",
        log_func=lambda level, asset, token, payload: rows.append((level, asset, token)),
    )

    assert result
    assert client.orders == [("tok1_no", 0.6, "BUY", 5.0)]
    assert ("LIVE-TRADE", "Crypto::BTCUSDT", "tok1_no") in rows


def test_live_rejected_buy_is_not_a_trade():
    executor, client = _live_executor({})
    client.order_response = {"error": "insufficient_funds"}

    assert _evaluate(executor) is None


def test_live_sell_posts_a_sell_at_the_given_price():
    executor, client = _live_executor({"tok1": 10.0})
    rows = []

    sale = executor.sell_position("tok1", 10.0, 0.55, log_func=lambda level, *a: rows.append(level))

    assert sale.shares == 10.0
    assert client.orders == [("tok1", 0.55, "SELL", 10.0)]
    assert rows == ["SELL"]


# ── An entry reports what was ordered: the Ledger records exactly that ───────

def test_an_entry_reports_the_token_side_price_and_shares_ordered():
    from trading.executor import PlacedEntry
    executor = _make_executor(venue=_listed_venue(yes_price=0.40))

    entry = _evaluate(executor, side="NO", price=0.40, bet=3.0)

    assert entry == PlacedEntry(token_id="tok1_no", side="NO", price=pytest.approx(0.60), shares=5.0)


def test_a_live_entry_reports_its_resting_order_id():
    """A live entry rests on the book; its order id is what lets the engine
    cancel it and check its fill later."""
    from trading.executor import TradeExecutor
    from tests.unit.test_clob_venue import StubClobClient
    from trading.clob_venue import ClobVenue
    client = StubClobClient(order_response={"orderID": "o-77"})
    executor = TradeExecutor(_dry_config(trading_mode="live_run"),
                             venue=ClobVenue(client=client, proxy_address="0xabc", http_get=None))

    entry = _evaluate(executor, side="YES", price=0.40, bet=2.0)

    assert entry.order_id == "o-77"


def test_an_entry_that_filled_at_once_has_no_order_to_follow():
    executor = _make_executor(venue=_listed_venue(yes_price=0.40))

    assert _evaluate(executor, price=0.40).order_id is None


def test_a_refused_entry_reports_nothing():
    from trading.fake_venue import FakeVenue
    executor = _make_executor(venue=FakeVenue(cash=1000.0))  # tok1 not listed

    assert _evaluate(executor) is None


def test_shares_are_whole_cents_never_over_budget():
    from trading.venue import whole_cent_shares
    assert whole_cent_shares(1.0, 0.3) == 3.33
    assert whole_cent_shares(3.0, 0.6) == 5.0
    assert whole_cent_shares(1.0, 0) is None


def test_every_market_field_reaches_the_venue():
    from dataclasses import astuple, replace
    from core.fees import FeeSchedule
    from trading.venue import MarketRef
    venue = _listed_venue()
    bought = []
    venue.buy = lambda market, *a, **kw: bought.append(market) or True
    market = replace(_valid_market(), condition_id="cond1", slug="btc-100k",
                     fee_schedule=FeeSchedule(0.05))

    _make_executor(venue=venue).evaluate_and_execute(
        market=market, fair_value=0.75, ev=0.50, current_poly_price=0.50,
        bet_amount_usd=2.0, side="YES", log_func=lambda *a, **kw: None,
    )

    # astuple, because MarketRef equality ignores the fee schedule.
    assert [astuple(m) for m in bought] == [
        astuple(MarketRef("tok1", "tok1_no", "cond1", "btc-100k", FeeSchedule(0.05))),
    ]
