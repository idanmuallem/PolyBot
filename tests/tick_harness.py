"""Test harness: one engine pipeline on FakeVenues and a real Ledger, driven
one tick at a time through SequentialTradingPipeline.tick().

    pipeline, ctx, rows = make_tick_pipeline(tmp_path, paper=FakeVenue(), live=live_fake())
    sw.write_live_trading_requested(ctx.db_path, True)
    await pipeline.tick()

Hunting finds nothing (QuietScanner), so a tick only does what the test
sets up. For real discovery pass hunters=[CryptoHunter(http_get=FakeGamma(
[gamma_event(...)]), data_client=FakeSpotVol({...}))].
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import List, Optional

import store.writer as sw
from core.bridge import DataBridge
from core.trading_config import TradingConfig
from core.wallet_context import WalletContext
from trading.executor import TradeExecutor
from trading.fake_venue import FakeVenue
from trading.ledger import Ledger
from trading.risk_manager import PortfolioManager


def live_fake(cash: float = 1000.0) -> FakeVenue:
    """A FakeVenue standing in for the live (CLOB) venue."""
    venue = FakeVenue(cash=cash)
    venue.name = "live"
    venue.settles_resolutions = False  # settles on-chain
    venue.snapshots_equity = False
    venue.fills_and_kills = False      # a part-filled order keeps resting
    return venue


class QuietScanner:
    """Hunter that never finds a market."""

    def get_active_markets(self, log_func):
        return []


class FixedMarketScanner:
    """Hunter that finds the same market on every scan, with a fixed live
    truth (the underlying's spot) for the brain."""

    def __init__(self, market, live_truth: float):
        self.market = market
        self.live_truth = live_truth

    def get_active_markets(self, log_func):
        return [(self.market, self)]

    def get_live_truth(self, market):
        return self.live_truth


class FakeGamma:
    """Gamma `/events` transport for CryptoHunter(http_get=...): serves
    *events* a page at a time by the request's limit/offset, and records
    every request's params."""

    def __init__(self, events):
        self.events = list(events)
        self.requests: List[dict] = []

    def __call__(self, url, params):
        self.requests.append(dict(params))
        offset, limit = int(params.get("offset", 0)), int(params.get("limit", 100))
        return self.events[offset:offset + limit]


class FakeSpotVol:
    """Spot/volatility client for CryptoHunter(data_client=...): a fixed
    spot per symbol (e.g. {"BTCUSDT": 97_000.0}); records every fetch."""

    def __init__(self, spots: dict, vol: float = 0.5):
        self.spots = dict(spots)
        self.vol = vol
        self.fetches: List[str] = []

    def get_enriched_data(self, symbol: str) -> dict:
        self.fetches.append(symbol)
        return {
            "spot_price": self.spots[symbol],
            "vol_30d": self.vol, "vol_60d": self.vol, "vol_90d": self.vol,
            "funding_rate": 0.0, "volume_24h": 0.0, "spread": 0.0,
        }

    def get_latest_value(self, symbol: str) -> float:
        self.fetches.append(symbol)
        return self.spots[symbol]


_AT_PRICE = object()


def gamma_event(title: str, token: str, price: float, volume: float = 500_000.0,
                question: Optional[str] = None, slug: Optional[str] = None,
                days: float = 10.0, bid=_AT_PRICE, ask=_AT_PRICE) -> dict:
    """One Gamma event holding one open market (YES token *token*, NO token
    *token*_no) last traded at *price*, expiring in *days*. The YES book's
    best *bid* and *ask* default to *price*; None leaves that quote out."""
    expiry = (datetime.now(timezone.utc) + timedelta(days=days)).isoformat()
    market = {
        "closed": False,
        "clobTokenIds": json.dumps([token, f"{token}_no"]),
        "lastTradePrice": price,
        "volume": volume,
        "question": question or title,
        "endDate": expiry,
        "conditionId": f"cond_{token}",
    }
    for key, quote in (("bestBid", bid), ("bestAsk", ask)):
        quote = price if quote is _AT_PRICE else quote
        if quote is not None:
            market[key] = quote
    return {
        "title": title,
        "slug": slug or title.lower().replace(" ", "-"),
        "markets": [market],
    }


def make_tick_pipeline(
    tmp_path,
    paper: Optional[FakeVenue] = None,
    live: Optional[FakeVenue] = None,
    active: str = "paper",
    config: Optional[TradingConfig] = None,
    balance: float = 100.0,
    scanner=None,
    clock=None,
    hunters: Optional[list] = None,
):
    """(pipeline, ctx, rows): rows collects every (level, token_id, payload)
    the engine logs. The venues present become ctx.venues; *active* is the
    one the executor starts on. *scanner* replaces the QuietScanner (e.g. a
    FixedMarketScanner); *hunters* (e.g. a CryptoHunter on a FakeGamma)
    get the real PolymarketScannerHunter instead. *clock* is the
    pipeline's UTC clock (callable)."""
    from hunters.scanner import PolymarketScannerHunter
    from trading.decision_pipeline import SequentialTradingPipeline

    db_path = str(tmp_path / "trades.db")
    sw.init_db(db_path)
    config = config or TradingConfig(
        trading_mode="dry_run" if active == "paper" else "live_run",
        min_ev=0.30, daily_limit_usd=15.0, max_bet_size_usd=3.0,
        max_daily_trades=10, min_trading_balance=1.0, loop_delay_seconds=0.01,
    )
    bridge = DataBridge()
    bridge.current_balance = balance
    bridge.current_portfolio = []
    ctx = WalletContext(wallet_id="test_wallet", config=config, bridge=bridge, db_path=db_path)
    ctx.ledger = Ledger(db_path)
    ctx.venues = {v.name: v for v in (paper, live) if v is not None}

    rows: List[tuple] = []

    def log_func(level, asset_type, token_id, payload):
        rows.append((level, token_id, payload))

    ctx.executor = TradeExecutor(config=config, venue=ctx.venues[active], ledger=ctx.ledger)
    if hunters is not None:
        scanner = PolymarketScannerHunter(bridge=bridge, executor=ctx.executor, config=config, hunters=hunters)
    ctx.scanner = scanner or QuietScanner()
    ctx.portfolio_manager = PortfolioManager(
        bridge=bridge, executor=ctx.executor, config=config,
        hunter=ctx.scanner, db_path=db_path, ledger=ctx.ledger, venues=ctx.venues,
    )
    pipeline = SequentialTradingPipeline(ctx=ctx, log_func=log_func, delay=0.01, clock=clock)
    return pipeline, ctx, rows


def levels(rows) -> List[str]:
    return [level for level, _, _ in rows]
