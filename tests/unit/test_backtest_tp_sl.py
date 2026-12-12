"""TP/SL backtest (scripts/backtest_tp_sl.py): pure functions over fixture
trades and price paths. No network: the HTTP getter is faked."""
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "scripts")))

import backtest_tp_sl as bt  # noqa: E402

H = 3600
T0 = 1_700_000_000 - (1_700_000_000 % H)  # an hour boundary


def _trade(token, price, ts):
    return {"asset": token, "price": price, "timestamp": ts}


def test_hourly_prices_keep_the_last_trade_of_each_hour_for_the_token():
    # Data API order: newest first.
    trades = [
        _trade("yes", 0.60, T0 + 2 * H + 10),
        _trade("no", 0.45, T0 + H + 50),
        _trade("yes", 0.55, T0 + H + 40),
        _trade("yes", 0.52, T0 + H + 5),
        _trade("yes", 0.50, T0 + 100),
    ]
    assert bt.hourly_prices(trades, "yes") == [(T0, 0.50), (T0 + H, 0.55), (T0 + 2 * H, 0.60)]


def _path(prices_and_fairs, resolved_yes, asset="BTC", market_id="m1"):
    points = [bt.PathPoint(T0 + i * H, p, f) for i, (p, f) in enumerate(prices_and_fairs)]
    return bt.MarketPath(market_id=market_id, asset=asset, points=points, resolved_yes=resolved_yes)


COSTS = bt.Costs(half_spread=0.02, fee_rate=0.05)


def test_worked_example_take_profit_exit_pays_spread_and_fee_on_both_legs():
    # h0: YES trades at 0.48, brain fair 0.70. Ask 0.50; fee 0.05*0.5*0.5 = 0.0125;
    #     cost/share 0.5125; EV 0.70/0.5125 - 1 = +36.6% >= MIN_EV -> buy YES at 0.50.
    # h1: trades 0.55 -> bid 0.53 -> +6% (no exit).
    # h2: trades 0.66 -> bid 0.64 -> +28% >= +25% take-profit. Sell at 0.64 less fee
    #     0.05*0.64*0.36 = 0.01152 -> 0.62848/share. P&L per $1 = 0.62848/0.5125 - 1.
    path = _path([(0.48, 0.70), (0.55, 0.70), (0.66, 0.70), (0.20, 0.70)], resolved_yes=False)

    trade = bt.replay(path, bt.ExitRule(take_profit=0.25, stop_loss=-0.25), costs=COSTS)

    assert trade.side == "YES"
    assert trade.entry_ts == T0
    assert trade.exit_ts == T0 + 2 * H
    assert trade.exit_reason == "TAKE-PROFIT"
    assert trade.pnl == pytest.approx(0.226302, abs=1e-6)


@pytest.mark.parametrize("resolved_yes, expected_pnl", [(True, 0.951220), (False, -1.0)])
def test_no_take_profit_no_stop_pays_the_market_outcome_at_resolution(resolved_yes, expected_pnl):
    # Same entry as the worked example (YES at 0.50, cost 0.5125/share); the path
    # passes +28% and -60% but no rule is on. Win pays 1/share: 1/0.5125 - 1.
    path = _path([(0.48, 0.70), (0.66, 0.70), (0.20, 0.70)], resolved_yes=resolved_yes)

    trade = bt.replay(path, bt.ExitRule(), costs=COSTS)

    assert trade.exit_reason == "RESOLVED"
    assert trade.exit_ts is None
    assert trade.pnl == pytest.approx(expected_pnl, abs=1e-6)


def test_no_side_stop_loss_sells_at_the_no_bid_less_fee():
    # h0: YES 0.40, fair 0.10. NO ask = 1 - 0.40 + 0.02 = 0.62; cost 0.62 + 0.05*0.62*0.38
    #     = 0.63178; EV 0.90/0.63178 - 1 = +42% -> buy NO at 0.62.
    # h1: YES 0.55 -> NO bid 0.45 - 0.02 = 0.43 -> -30.6% <= -25% stop.
    #     Sell 0.43 less 0.05*0.43*0.57 -> P&L 0.417745/0.63178 - 1 = -0.338781.
    path = _path([(0.40, 0.10), (0.55, 0.10)], resolved_yes=False)

    trade = bt.replay(path, bt.ExitRule(take_profit=0.25, stop_loss=-0.25), costs=COSTS)

    assert (trade.side, trade.entry_price, trade.exit_reason) == ("NO", pytest.approx(0.62), "STOP-LOSS")
    assert trade.pnl == pytest.approx(-0.338781, abs=1e-6)


def test_no_entry_when_the_executable_price_is_outside_the_bounds_or_ev_is_short():
    # h0: YES ask 0.87 is above the 0.80 ceiling even though the brain loves it,
    #     and NO's 0.17 is below the floor. h1: fair barely above price, EV short.
    path = _path([(0.85, 0.99), (0.50, 0.52)], resolved_yes=True)

    assert bt.replay(path, bt.ExitRule(), costs=COSTS) is None


def test_volatility_scaled_stop_sits_a_multiple_of_recent_hourly_moves_below_entry():
    # Hours 0-2 trade at fair (no edge). Hour 3 is the worked-example entry: YES at
    # 0.50. YES moves before entry: +0.02, -0.04, 0.00 -> sample stdev 0.030551; x2
    # puts the stop at bid <= 0.50 - 0.061101 = 0.438899, i.e. -12.2%, not a fixed %.
    # h4: bid 0.45 holds. h5: bid 0.43 stops: 0.417745/0.5125 - 1 = -0.184888.
    path = _path(
        [(0.50, 0.50), (0.52, 0.52), (0.48, 0.48), (0.48, 0.70), (0.47, 0.70), (0.45, 0.70)],
        resolved_yes=True,
    )
    rule = bt.ExitRule(take_profit=0.25, vol_stop_mult=2.0)

    trade = bt.replay(path, rule, costs=COSTS)

    assert trade.entry_ts == T0 + 3 * H
    assert (trade.exit_ts, trade.exit_reason) == (T0 + 5 * H, "STOP-LOSS")
    assert trade.pnl == pytest.approx(-0.184888, abs=1e-6)
    assert trade.rule == "TP +25% / SL vol x2"


JAN_2024 = 1_704_067_200  # 2024-01-01T00:00Z
FEB_2024 = 1_706_745_600  # 2024-02-01T00:00Z


def _sim(asset, ts, pnl, rule="TP +25% / SL -25%"):
    return bt.SimTrade(f"m{ts}", asset, rule, "YES", ts, 0.5, None, "RESOLVED", pnl)


def test_summary_reports_pnl_win_rate_and_worst_drawdown_split_by_asset_and_period():
    trades = [
        _sim("BTC", JAN_2024 + H, 0.5),
        _sim("ETH", JAN_2024 + 2 * H, -0.3),
        _sim("BTC", FEB_2024 + H, -0.4),
        _sim("BTC", FEB_2024 + 2 * H, 0.1),
    ]

    rows = {(r.rule, r.group): r for r in bt.summarize(trades)}

    def check(group, n, total, win_rate, drawdown):
        r = rows[("TP +25% / SL -25%", group)]
        assert (r.trades, r.total_pnl, r.win_rate, r.worst_drawdown) == (
            n, pytest.approx(total), pytest.approx(win_rate), pytest.approx(drawdown),
        )

    # Cumulative P&L in entry order: 0.5, 0.2, -0.2, -0.1 -> peak 0.5, trough -0.2.
    check("all", 4, -0.1, 0.5, 0.7)
    check("asset BTC", 3, 0.2, 2 / 3, 0.4)
    check("asset ETH", 1, -0.3, 0.0, 0.3)
    check("period 2024-01", 2, 0.2, 0.5, 0.3)
    check("period 2024-02", 2, -0.3, 0.5, 0.4)


def test_exit_grid_crosses_every_take_profit_with_every_stop_plus_a_volatility_stop():
    labels = [r.label for r in bt.exit_grid()]

    assert len(labels) == 7 * 6 + 7 == len(set(labels))
    for label in ("TP none / SL none", "TP +10% / SL -50%", "TP +35% / SL none", "TP none / SL vol x2"):
        assert label in labels


def test_run_grid_replays_each_market_under_each_rule_and_skips_markets_with_no_entry():
    entered = _path([(0.48, 0.70), (0.66, 0.70)], resolved_yes=False, market_id="a")
    skipped = _path([(0.50, 0.50)], resolved_yes=True, market_id="b")
    rules = [bt.ExitRule(take_profit=0.25), bt.ExitRule()]

    trades = bt.run_grid([entered, skipped], rules, costs=COSTS)

    assert [(t.market_id, t.exit_reason) for t in trades] == [("a", "TAKE-PROFIT"), ("a", "RESOLVED")]


class FakeGetter:
    """Stands in for the HTTP getter: serves canned JSON by (url, offset)."""

    def __init__(self, pages):
        self.pages = pages
        self.calls = []

    def __call__(self, url, params):
        self.calls.append((url, dict(params)))
        return self.pages.get((url, params["offset"]), [])


def test_fetch_trades_pages_by_offset_until_an_empty_page():
    page = [_trade("yes", 0.5, T0 + i) for i in range(2)]
    get = FakeGetter({(bt.TRADES_URL, 0): page, (bt.TRADES_URL, 2): page[:1]})

    trades = bt.fetch_trades(get, "0xcond", page_limit=2)

    assert len(trades) == 3
    assert [c[1]["offset"] for c in get.calls] == [0, 2, 4]
    assert get.calls[0][1]["market"] == "0xcond"


def _gamma_market(question, yes_price, **extra):
    m = {
        "id": question[:8],
        "question": question,
        "conditionId": "0x" + question[:4],
        "closed": True,
        "outcomes": '["Yes", "No"]',
        "outcomePrices": f'["{yes_price}", "{1 - yes_price}"]',
        "clobTokenIds": '["tok-yes", "tok-no"]',
        "endDate": "2024-01-31T23:59:00Z",
    }
    m.update(extra)
    return m


def test_find_hit_markets_keeps_resolved_btc_eth_sol_hit_markets_with_their_outcome():
    events = [
        {"title": "What price will Bitcoin hit in January?", "markets": [
            _gamma_market("Will Bitcoin reach $50,000 in January?", 1),
            _gamma_market("Will Bitcoin dip to $30,000 in January?", 0),
            _gamma_market("Will Bitcoin reach $90,000 in January?", 0.5),  # not resolved
        ]},
        {"title": "What price will Solana hit in January?", "markets": [
            _gamma_market("Will Solana reach $200 in January?", 0),
        ]},
        {"title": "What price will Pete Hegseth hit?", "markets": [
            _gamma_market("Will Hegseth reach 50%?", 1),
        ]},
        {"title": "Bitcoin above $40k on Jan 31?", "markets": [
            _gamma_market("Bitcoin above $40k on Jan 31?", 1),
        ]},
    ]
    get = FakeGetter({(bt.GAMMA_EVENTS_URL, 0): events})

    markets = bt.find_hit_markets(get)

    assert [(m.asset, m.question, m.resolved_yes, m.yes_token) for m in markets] == [
        ("BTC", "Will Bitcoin reach $50,000 in January?", True, "tok-yes"),
        ("BTC", "Will Bitcoin dip to $30,000 in January?", False, "tok-yes"),
        ("SOL", "Will Solana reach $200 in January?", False, "tok-yes"),
    ]
    params = get.calls[0][1]
    assert (params["tag_slug"], params["closed"], params["limit"]) == ("crypto", "true", 100)


def test_build_path_prices_each_trading_hour_before_the_end_and_replays_end_to_end():
    market = bt.HitMarket("m1", "0xc", "ETH", "Will Ethereum reach $5,000?", "yes", False, T0 + 3 * H)
    trades = [  # newest first, as the Data API returns them
        _trade("yes", 0.99, T0 + 3 * H + 60),  # after the end: dropped
        _trade("yes", 0.66, T0 + 2 * H + 30),
        _trade("yes", 0.48, T0 + 30),
    ]
    asked = []

    def fair_yes_at(ts, price_yes):
        asked.append((ts, price_yes))
        return 0.70

    path = bt.build_path(market, trades, fair_yes_at)

    assert asked == [(T0, 0.48), (T0 + 2 * H, 0.66)]
    assert (path.asset, path.resolved_yes) == ("ETH", False)
    # The worked example again: YES at 0.50, take-profit at bid 0.64.
    trade = bt.replay(path, bt.ExitRule(take_profit=0.25), costs=COSTS)
    assert trade.pnl == pytest.approx(0.226302, abs=1e-6)
