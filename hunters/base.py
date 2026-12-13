"""
Base classes for all market hunters.

A Hunter discovers Polymarket markets matching a specific asset domain
(Crypto, Economy) and returns every qualifying candidate for evaluation.
"""

import json
import re
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional

from curl_cffi import requests as crequests
from core.fees import fee_schedule_from_gamma
from core.models import MarketData, PRICE_FLOOR, PRICE_CEILING


def gamma_get(url: str, params: dict) -> Any:
    """GET a Gamma endpoint and return its parsed JSON body."""
    resp = crequests.get(url, params=params, impersonate="chrome120", timeout=15)
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}")
    return resp.json()


def match_whole_word(text: str, words_by_asset: Dict[str, tuple]) -> Optional[str]:
    """The one asset whose words appear in *text* as whole words, or None
    when none or several do ("Hegseth" is not ETH)."""
    text = (text or "").lower()
    found = {
        asset for asset, words in words_by_asset.items()
        if re.search(r"\b(?:" + "|".join(re.escape(w.lower()) for w in words) + r")\b", text)
    }
    return found.pop() if len(found) == 1 else None


def _quote(value: Any) -> Optional[float]:
    """A Gamma bestBid/bestAsk as a price in (0, 1), or None when missing."""
    try:
        price = float(value)
    except (TypeError, ValueError):
        return None
    return price if 0.0 < price < 1.0 else None


class BaseHunter(ABC):
    """Abstract interface every hunter must satisfy."""

    @abstractmethod
    def hunt(self, log_func: Optional[Callable] = None) -> List[MarketData]:
        """Return every market that qualifies for evaluation this tick.
        *log_func(level, asset_type, token_id, payload)*, when given,
        receives the per-market skip rows."""

    @abstractmethod
    def get_anchor_value(self) -> Optional[float]:
        """Return the current real-world reference value (price, rate, …)."""

    @abstractmethod
    def get_live_truth(self, market: MarketData) -> Optional[float]:
        """Return the live external value relevant to *market*."""

    @abstractmethod
    def get_topic_type(self) -> str:
        """Short domain identifier, e.g. 'Crypto', 'Economy'."""


class BasePolymarketHunter(BaseHunter):
    """Shared discovery for hunters that read the Polymarket Gamma API.

    One tagged `/events` fetch (``TAG_SLUG``: active, not closed, by volume,
    paginated with ``limit`` and ``offset``) per tick. Concrete subclasses
    supply the domain hooks:
      - :meth:`match_asset`    – the asset an event is about, or None
      - :meth:`anchor_for`     – that asset's real-world value this tick
      - :meth:`extract_strike` – parse a numeric strike from market text
    """

    POLYMARKET_BASE = "https://gamma-api.polymarket.com/events"
    TAG_SLUG: str = ""
    PAGE_SIZE = 100
    # A safety cap on requests per hunt, not a filter: reaching it with a
    # full last page logs a HUNT-WARN row, since events past it go unseen.
    MAX_PAGES = 20

    PRICE_FLOOR = PRICE_FLOOR
    PRICE_CEILING = PRICE_CEILING
    MIN_VOLUME = 50_000

    def __init__(
        self,
        http_get: Optional[Callable[[str, dict], Any]] = None,
        polymarket_base: str = POLYMARKET_BASE,
    ):
        """*http_get(url, params)* returns a Gamma response's parsed JSON
        (default: `gamma_get`); tests pass a fake transport."""
        self.http_get = http_get or gamma_get
        self.polymarket_base = polymarket_base

    def hunt(self, log_func: Optional[Callable] = None) -> List[MarketData]:
        tag = self.__class__.__name__
        log_func = log_func or (lambda *args: None)
        found: List[MarketData] = []
        rejected = {"no_asset": 0, "no_anchor": 0, "no_quote": 0, "price": 0, "no_strike": 0, "volume": 0}

        for event in self._events(log_func):
            asset = self.match_asset(event)
            if asset is None:
                rejected["no_asset"] += 1
                continue
            anchor = self.anchor_for(asset)
            if not anchor or anchor <= 0:
                rejected["no_anchor"] += 1
                continue
            for market in event.get("markets", []):
                candidate = self._qualify(event, market, asset, anchor, rejected, log_func)
                if candidate is not None:
                    found.append(candidate)

        # One summary line per hunt, never one per market: per-market prints
        # once grew the container log to 3+ GB and filled the disk.
        print(f"[{tag}] {len(found)} candidates | rejected {rejected}")
        return found

    def _events(self, log_func):
        """Every event of the tagged fetch, one request per page, up to
        MAX_PAGES pages."""
        tag = self.__class__.__name__
        for page in range(self.MAX_PAGES):
            params = {
                "tag_slug": self.TAG_SLUG,
                "active": "true",
                "closed": "false",
                "order": "volume",
                "ascending": "false",
                "limit": self.PAGE_SIZE,
                "offset": page * self.PAGE_SIZE,
            }
            try:
                events = self.http_get(self.polymarket_base, params)
            except Exception as e:
                print(f"[{tag}] Scan error on page {page}: {str(e).encode('ascii', errors='replace').decode()}")
                return
            if not events:
                return
            yield from events
            if len(events) < self.PAGE_SIZE:
                return
        log_func("HUNT-WARN", tag, "", {
            "reason": "page_cap_reached",
            "max_pages": self.MAX_PAGES,
            "events": self.MAX_PAGES * self.PAGE_SIZE,
        })

    def _qualify(self, event, market, asset, anchor, rejected, log_func) -> Optional[MarketData]:
        """*market* as a candidate, or None when it fails a filter (open,
        quotes, price bounds, strike found, volume)."""
        if market.get("closed"):
            return None

        tokens = market.get("clobTokenIds")
        if isinstance(tokens, str):
            try:
                tokens = json.loads(tokens)
            except Exception:
                tokens = None
        if not (isinstance(tokens, list) and tokens):
            return None
        market_id = str(tokens[0]).strip()
        no_market_id = str(tokens[1]).strip() if len(tokens) > 1 else None

        # Entries are judged on the Executable price (YES: best ask, NO: one
        # minus the best bid); without both quotes there is nothing to judge.
        best_bid, best_ask = _quote(market.get("bestBid")), _quote(market.get("bestAsk"))
        if best_bid is None or best_ask is None:
            rejected["no_quote"] += 1
            log_func("FILTERED", f"{self.get_topic_type()}::{asset}", market_id, {
                "market_name": market.get("question") or event.get("title", ""),
                "reason": "no_quote",
                "best_bid": market.get("bestBid"),
                "best_ask": market.get("bestAsk"),
            })
            return None
        # The bounds apply to the side the brain picks; a market qualifies
        # while either side is inside them.
        if not any(self.PRICE_FLOOR <= price <= self.PRICE_CEILING for price in (best_ask, 1.0 - best_bid)):
            rejected["price"] += 1
            return None
        current_price = float(market.get("lastTradePrice") or 0)

        full_text = " ".join(filter(None, [
            event.get("title"),
            market.get("groupItemTitle"),
            market.get("title"),
            market.get("question"),
        ]))
        valid_strike = self.extract_strike(full_text, anchor)
        if valid_strike is None:
            rejected["no_strike"] += 1
            return None

        volume = float(
            market.get("volume")
            or market.get("liquidity")
            or market.get("tradingVolume")
            or 0
        )
        if volume < self.MIN_VOLUME:
            rejected["volume"] += 1
            return None

        market_name = (
            f"{event.get('title', '')} - {market.get('groupItemTitle', '')}".strip(" -")
            or market.get("question", "unknown")
        )
        return MarketData(
            market_id=market_id,
            asset_type=f"{self.get_topic_type()}::{asset}",
            strike_price=valid_strike,
            question=market.get("question"),
            market_name=market_name,
            initial_price=current_price,
            volume=volume,
            expiry_date=market.get("endDateIso") or market.get("endDate") or event.get("endDate") or None,
            no_market_id=no_market_id,
            condition_id=market.get("conditionId") or market.get("condition_id"),
            slug=market.get("slug") or event.get("slug"),
            description=market.get("description") or event.get("description") or "",
            fee_schedule=fee_schedule_from_gamma(market),
            best_bid=best_bid,
            best_ask=best_ask,
        )

    @abstractmethod
    def match_asset(self, event: Dict[str, Any]) -> Optional[str]:
        """The asset *event* is about (e.g. "BTCUSDT"), matched by whole
        word on its title/slug, or None to skip the event."""

    @abstractmethod
    def anchor_for(self, asset: str) -> Optional[float]:
        """*asset*'s real-world reference value, used to validate strikes."""

    @abstractmethod
    def extract_strike(self, text: str, anchor: float) -> Optional[float]:
        """Parse a numeric strike value from *text* given the current *anchor*."""
