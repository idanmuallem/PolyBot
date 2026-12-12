"""Backtest take-profit / stop-loss on real price paths (#85).

Collects resolved BTC/ETH/SOL "What price will ... hit" markets from Gamma,
rebuilds each YES token's hourly price path from Data API /trades (offset
pagination, newest first; the CLOB prices-history endpoint is retired), and
replays the bot's entry rule on it: the side with the better EV on its
Executable price plus taker fee, inside PRICE_FLOOR..PRICE_CEILING, at or
above MIN_EV, priced by the crypto brain calibrated with entry_k. Each entered
market is then replayed under a grid of take-profit / stop-loss pairs
(measured on the held token's bid, as the bot does) plus a volatility-scaled
stop. Trades give one price, not a book, so the ask and bid are modelled as
that price +/- a half spread; every simulated entry and exit pays it and the
taker fee. A trade no rule closes is paid at resolution. Prints total P&L, win
rate and worst drawdown per pair, overall, per asset and per month.

One entry per market (the first hour the rule fires); no re-entry after an
exit, as the 24h cooldown would mostly forbid it. Runtime code is untouched.

Usage:
    python scripts/backtest_tp_sl.py [--max-markets 60] [--half-spread 0.01]
        [--fee-rate 0.03] [--entry-k 0.4] [--min-ev 0.2]
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import re
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.fees import FeeSchedule  # noqa: E402
from core.models import PRICE_CEILING, PRICE_FLOOR  # noqa: E402
from core.trading_config import DEFAULT_MIN_EV  # noqa: E402

HOUR = 3600
VOL_LOOKBACK_HOURS = 24

GAMMA_EVENTS_URL = "https://gamma-api.polymarket.com/events"
TRADES_URL = "https://data-api.polymarket.com/trades"
TRADES_PAGE_LIMIT = 500
# The Data API refuses deep offsets; past this a path keeps only its newest trades.
TRADES_MAX_OFFSET = 10_000

# Whole-word asset names on the event title (so "Hegseth" is never ETH).
ASSET_PATTERNS = {
    "BTC": re.compile(r"\b(bitcoin|btc)\b", re.IGNORECASE),
    "ETH": re.compile(r"\b(ethereum|eth)\b", re.IGNORECASE),
    "SOL": re.compile(r"\b(solana|sol)\b", re.IGNORECASE),
}
HIT_EVENT = re.compile(r"\bwhat price will\b.*\bhit\b", re.IGNORECASE)


@dataclass(frozen=True)
class HitMarket:
    market_id: str
    condition_id: str
    asset: str
    question: str
    yes_token: str
    resolved_yes: bool
    end_ts: int


def fetch_trades(get_json, condition_id, page_limit=TRADES_PAGE_LIMIT, max_offset=TRADES_MAX_OFFSET):
    """Every Data API /trades row of a market. The endpoint has no time
    filter, only offset pagination, newest first, so walk the pages until an
    empty one (or max_offset)."""
    trades, offset = [], 0
    while offset <= max_offset:
        page = get_json(TRADES_URL, {"market": condition_id, "limit": page_limit, "offset": offset})
        if not page:
            break
        trades.extend(page)
        offset += page_limit
    return trades


def _asset_of(title: str) -> Optional[str]:
    for asset, pattern in ASSET_PATTERNS.items():
        if pattern.search(title):
            return asset
    return None


def _hit_market(market, asset) -> Optional[HitMarket]:
    try:
        outcomes = [str(o).lower() for o in json.loads(market["outcomes"])]
        prices = [float(p) for p in json.loads(market["outcomePrices"])]
        tokens = json.loads(market["clobTokenIds"])
        yes = outcomes.index("yes")
        end = datetime.fromisoformat(str(market["endDate"]).replace("Z", "+00:00"))
    except (KeyError, ValueError, TypeError):
        return None
    if not market.get("closed") or not market.get("conditionId"):
        return None
    if prices[yes] >= 0.99:
        resolved_yes = True
    elif prices[yes] <= 0.01:
        resolved_yes = False
    else:
        return None  # not resolved
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)
    return HitMarket(str(market.get("id")), market["conditionId"], asset, market.get("question", ""),
                     tokens[yes], resolved_yes, int(end.timestamp()))


def find_hit_markets(get_json, max_events=2_000) -> list:
    """Resolved BTC/ETH/SOL markets of the closed "What price will ... hit"
    crypto events on Gamma (tag_slug=crypto, limit=100 and offset)."""
    markets, offset = [], 0
    while offset < max_events:
        events = get_json(GAMMA_EVENTS_URL, {
            "tag_slug": "crypto", "closed": "true", "limit": 100, "offset": offset,
            "order": "volume", "ascending": "false",
        })
        if not events:
            break
        for event in events:
            title = str(event.get("title", ""))
            asset = _asset_of(title)
            if asset is None or not HIT_EVENT.search(title):
                continue
            for market in event.get("markets") or []:
                hit = _hit_market(market, asset)
                if hit is not None:
                    markets.append(hit)
        offset += 100
    return markets


def hourly_prices(trades, token_id):
    """The token's hourly price path from Data API /trades rows: the last
    trade price in each hour that saw a trade, oldest hour first."""
    last = {}
    for tr in trades:
        if tr.get("asset") != token_id:
            continue
        ts = int(tr["timestamp"])
        hour = ts - ts % HOUR
        if hour not in last or ts >= last[hour][0]:
            last[hour] = (ts, float(tr["price"]))
    return [(hour, last[hour][1]) for hour in sorted(last)]


@dataclass(frozen=True)
class PathPoint:
    ts: int            # hour start, unix seconds
    price_yes: float   # last YES trade price in the hour
    fair_yes: float    # the brain's calibrated YES probability at that hour


@dataclass(frozen=True)
class MarketPath:
    market_id: str
    asset: str
    points: list
    resolved_yes: bool


@dataclass(frozen=True)
class Costs:
    """Trades give one price, not a book: the ask and the bid are modelled as
    that price plus / minus half_spread. The taker fee uses Polymarket's
    formula (core/fees.py) at fee_rate."""
    half_spread: float = 0.01
    fee_rate: float = 0.03

    @property
    def schedule(self) -> FeeSchedule:
        return FeeSchedule(rate=self.fee_rate)


@dataclass(frozen=True)
class EntryRule:
    """The bot's entry rule: the side with the higher EV on its Executable
    price (plus fee), inside the price bounds, at or above MIN_EV."""
    min_ev: float = DEFAULT_MIN_EV
    price_floor: float = PRICE_FLOOR
    price_ceiling: float = PRICE_CEILING


@dataclass(frozen=True)
class ExitRule:
    """Take-profit / stop-loss as fractions of the entry price (None: rule
    off). vol_stop_mult replaces the fixed stop with one sized to the held
    token's recent hourly volatility (see replay)."""
    take_profit: Optional[float] = None
    stop_loss: Optional[float] = None
    vol_stop_mult: Optional[float] = None

    @property
    def label(self) -> str:
        tp = "none" if self.take_profit is None else f"+{self.take_profit:.0%}"
        if self.vol_stop_mult is not None:
            sl = f"vol x{self.vol_stop_mult:g}"
        else:
            sl = "none" if self.stop_loss is None else f"{self.stop_loss:.0%}"
        return f"TP {tp} / SL {sl}"


@dataclass(frozen=True)
class SimTrade:
    market_id: str
    asset: str
    rule: str
    side: str
    entry_ts: int
    entry_price: float
    exit_ts: Optional[int]   # None: held to resolution
    exit_reason: str         # TAKE-PROFIT, STOP-LOSS or RESOLVED
    pnl: float               # per `stake` dollars, net of spread and fees


def _held_price(point: PathPoint, side: str) -> float:
    return point.price_yes if side == "YES" else 1.0 - point.price_yes


def _entry(path: MarketPath, entry: EntryRule, costs: Costs):
    """(index, side, entry price, cost per share) of the first hour the
    entry rule fires, or None."""
    for i, point in enumerate(path.points):
        best = None
        for side, fair in (("YES", point.fair_yes), ("NO", 1.0 - point.fair_yes)):
            price = _held_price(point, side) + costs.half_spread
            if not (entry.price_floor <= price <= entry.price_ceiling):
                continue
            cost = costs.schedule.cost_per_share(price)
            ev = fair / cost - 1.0
            if ev >= entry.min_ev and (best is None or ev > best[0]):
                best = (ev, side, price, cost)
        if best is not None:
            return i, best[1], best[2], best[3]
    return None


def _vol_stop(history, side, entry_price, mult):
    """A stop *mult* sample deviations of the held token's hourly price moves
    (over the last VOL_LOOKBACK_HOURS observed hours up to entry) below the
    entry price, as a fraction of it; None (no stop) without two moves."""
    prices = [_held_price(p, side) for p in history[-(VOL_LOOKBACK_HOURS + 1):]]
    moves = [b - a for a, b in zip(prices, prices[1:])]
    if len(moves) < 2:
        return None
    return -mult * statistics.stdev(moves) / entry_price


def replay(
    path: MarketPath,
    rule: ExitRule,
    entry: EntryRule = EntryRule(),
    costs: Costs = Costs(),
    stake: float = 1.0,
) -> Optional[SimTrade]:
    """Replay one market: enter on the entry rule, then check the exit rule
    on each later hour against the held token's modelled bid. A trade no
    rule closes is paid at resolution (1 per share if its side won)."""
    found = _entry(path, entry, costs)
    if found is None:
        return None
    i, side, entry_price, cost = found
    shares = stake / cost
    stop_loss = rule.stop_loss
    if rule.vol_stop_mult is not None:
        stop_loss = _vol_stop(path.points[: i + 1], side, entry_price, rule.vol_stop_mult)

    for point in path.points[i + 1:]:
        bid = _held_price(point, side) - costs.half_spread
        if bid <= 0:
            continue
        change = (bid - entry_price) / entry_price
        reason = None
        if rule.take_profit is not None and change >= rule.take_profit:
            reason = "TAKE-PROFIT"
        elif stop_loss is not None and change <= stop_loss:
            reason = "STOP-LOSS"
        if reason:
            proceeds = shares * (bid - costs.schedule.per_share(bid))
            return SimTrade(path.market_id, path.asset, rule.label, side,
                            path.points[i].ts, entry_price, point.ts, reason, proceeds - stake)

    won = path.resolved_yes == (side == "YES")
    return SimTrade(path.market_id, path.asset, rule.label, side,
                    path.points[i].ts, entry_price, None, "RESOLVED",
                    (shares if won else 0.0) - stake)


@dataclass(frozen=True)
class SummaryRow:
    rule: str
    group: str           # "all", "asset BTC", "period 2024-01", ...
    trades: int
    total_pnl: float
    win_rate: float
    worst_drawdown: float  # largest peak-to-trough fall of cumulative P&L


def _period(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m")


def _row(rule: str, group: str, trades) -> SummaryRow:
    trades = sorted(trades, key=lambda t: t.entry_ts)
    cumulative = peak = worst = 0.0
    for t in trades:
        cumulative += t.pnl
        peak = max(peak, cumulative)
        worst = max(worst, peak - cumulative)
    wins = sum(1 for t in trades if t.pnl > 0)
    return SummaryRow(rule, group, len(trades), cumulative, wins / len(trades), worst)


def summarize(trades) -> list:
    """One row per exit rule for all trades, then per asset and per month
    (UTC, of the entry), so a pair that is stable can be told from a lucky one."""
    groups: dict = {}
    for t in trades:
        for group in ("all", f"asset {t.asset}", f"period {_period(t.entry_ts)}"):
            groups.setdefault((t.rule, group), []).append(t)
    return [_row(rule, group, ts) for (rule, group), ts in groups.items()]


TAKE_PROFITS = (0.10, 0.15, 0.20, 0.25, 0.35, 0.50, None)
STOP_LOSSES = (-0.10, -0.15, -0.25, -0.35, -0.50, None)
VOL_STOP_MULT = 2.0


def exit_grid() -> list:
    """Every take-profit x every stop-loss, plus each take-profit with the
    volatility-scaled stop."""
    rules = [ExitRule(tp, sl) for tp in TAKE_PROFITS for sl in STOP_LOSSES]
    rules += [ExitRule(tp, vol_stop_mult=VOL_STOP_MULT) for tp in TAKE_PROFITS]
    return rules


def run_grid(paths, rules, entry: EntryRule = EntryRule(), costs: Costs = Costs(), stake: float = 1.0) -> list:
    """Replay every path under every rule; markets the entry rule never
    enters produce no trade."""
    trades = []
    for path in paths:
        for rule in rules:
            trade = replay(path, rule, entry, costs, stake)
            if trade is not None:
                trades.append(trade)
    return trades


def build_path(market: HitMarket, trades, fair_yes_at) -> MarketPath:
    """The market's hourly YES path before its end, each hour priced by
    fair_yes_at(hour_ts, price_yes) -> the brain's calibrated YES probability."""
    points = [
        PathPoint(ts, price, fair_yes_at(ts, price))
        for ts, price in hourly_prices(trades, market.yes_token)
        if ts < market.end_ts
    ]
    return MarketPath(market.market_id, market.asset, points, market.resolved_yes)


# --- Network and brain glue (not exercised by tests) ------------------------

def _http_get_json(url, params):
    from curl_cffi import requests

    for _ in range(3):
        try:
            r = requests.get(url, params=params, impersonate="chrome120", timeout=20)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        time.sleep(1.0)
    return []


def _hourly_closes(asset, start_ts, end_ts):
    """{hour_ts: close} of Binance <asset>/USDT 1h candles over the range."""
    import ccxt

    exchange = ccxt.binance()
    closes, since = {}, start_ts * 1000
    while since < end_ts * 1000:
        candles = exchange.fetch_ohlcv(f"{asset}/USDT", timeframe="1h", since=since, limit=1000)
        if not candles:
            break
        for ms, _o, _h, _l, close, _v in candles:
            closes[ms // 1000] = float(close)
        since = candles[-1][0] + HOUR * 1000
    return closes


def _realized_vol(closes):
    returns = [math.log(b / a) for a, b in zip(closes, closes[1:]) if a > 0 and b > 0]
    if len(returns) < 2:
        return None
    return statistics.stdev(returns) * math.sqrt(24 * 365)


def _fair_yes_fn(market, closes_by_hour, entry_k):
    """fair_yes_at for one market: the brain's raw probability from Binance
    spot and 30-day hourly realized vol at that hour, calibrated toward the
    trade price with market_anchored_shrink at entry_k, as the bot does.
    Mirrors HybridCryptoBrain.evaluate_fair_value for touch markets: the
    distance skew on vol, the short-term model under one day, first-passage
    otherwise (keyword inversion only on the short-term path)."""
    from brains.crypto import HybridCryptoBrain
    from brains.pricing_engine import market_anchored_shrink
    from hunters.parsers import extract_crypto_strike

    brain = HybridCryptoBrain()
    hours = sorted(closes_by_hour)
    downward = any(k in market.question.lower() for k in ("below", "under", "less", "down", "lower", "dip"))

    def fair_yes_at(ts, price_yes):
        lo = bisect.bisect_right(hours, ts - 30 * 24 * HOUR)
        hi = bisect.bisect_right(hours, ts)
        window = [closes_by_hour[h] for h in hours[lo:hi]]
        vol = _realized_vol(window)
        if vol is None:
            return price_yes
        spot = window[-1]
        strike = extract_crypto_strike(market.question, spot)
        if not strike:
            return price_yes
        vol *= 1.0 + abs(math.log(spot / strike))
        tte_days = (market.end_ts - ts) / 86400.0
        if tte_days < 1.0:
            raw = brain._price_short_term(spot, strike)
            raw = 1.0 - raw if downward else raw
        else:
            raw = brain._price_first_passage(spot, strike, tte_days, vol)
        return market_anchored_shrink(raw, price_yes, entry_k)

    return fair_yes_at


def _print_table(rows):
    print(f"{'rule':<26} {'group':<16} {'trades':>6} {'P&L':>9} {'win%':>6} {'max DD':>8}")
    order = {"all": 0, "asset": 1, "period": 2}
    for r in sorted(rows, key=lambda r: (order[r.group.split()[0]], r.group, -r.total_pnl)):
        print(f"{r.rule:<26} {r.group:<16} {r.trades:>6} {r.total_pnl:>+9.2f} "
              f"{r.win_rate:>6.0%} {r.worst_drawdown:>8.2f}")


def main(argv=None):
    from core.trading_config import DEFAULT_ENTRY_K

    parser = argparse.ArgumentParser(description="Fit take-profit / stop-loss on resolved hit markets.")
    parser.add_argument("--max-markets", type=int, default=60)
    parser.add_argument("--half-spread", type=float, default=Costs.half_spread)
    parser.add_argument("--fee-rate", type=float, default=Costs.fee_rate)
    parser.add_argument("--entry-k", type=float, default=DEFAULT_ENTRY_K)
    parser.add_argument("--min-ev", type=float, default=DEFAULT_MIN_EV)
    args = parser.parse_args(argv)

    markets = find_hit_markets(_http_get_json)[: args.max_markets]
    print(f"{len(markets)} resolved hit markets")
    trades_by_market = {}
    for n, m in enumerate(markets, 1):
        print(f"[{n}/{len(markets)}] trades for {m.question}")
        trades_by_market[m.market_id] = fetch_trades(_http_get_json, m.condition_id)

    closes = {}
    for asset in {m.asset for m in markets}:
        mine = [m for m in markets if m.asset == asset]
        first = min((int(t["timestamp"]) for m in mine for t in trades_by_market[m.market_id]),
                    default=min(m.end_ts for m in mine))
        closes[asset] = _hourly_closes(asset, first - 31 * 24 * HOUR, max(m.end_ts for m in mine))

    paths = [
        build_path(m, trades_by_market[m.market_id], _fair_yes_fn(m, closes[m.asset], args.entry_k))
        for m in markets
    ]
    entry = EntryRule(min_ev=args.min_ev)
    costs = Costs(half_spread=args.half_spread, fee_rate=args.fee_rate)
    _print_table(summarize(run_grid(paths, exit_grid(), entry, costs)))


if __name__ == "__main__":
    main()
