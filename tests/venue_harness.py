"""Test harness for Venue adapters.

Each harness exposes the same "exchange" controls a test needs to set up a
scenario, whatever venue is under test:

    list_market(ref, yes_price)       -- make a binary market tradeable
    set_price(ref, side, price)       -- move one side's price
    set_bid(ref, side, bid)           -- one side's best bid apart from its price (None: no bid)
    limit_depth(ref, side, shares)    -- only this many shares are there to be taken
    close_market(ref, winning_side)   -- close the market with a winner
    fail_position_reads()             -- positions can't be read (an outage)
    restore_position_reads()          -- ... until this

PmTraderMarketStub stands in for pm_trader's network client
(PolymarketClient), so PaperVenue runs a real pm_trader Engine and sqlite
ledger in a temp dir with no network access.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

from trading.venue import MarketRef, SellFill, normalize_side

_BOOK_DEPTH = 1_000_000.0


# A sale of everything asked for, at the price the caller saw (for executor mocks).
SOLD_ALL = SellFill(float("inf"))


class PmTraderMarketStub:
    """Duck-types pm_trader.api.PolymarketClient for the calls Engine makes."""

    def __init__(self) -> None:
        # key (slug or condition_id) -> market record
        self._markets: Dict[str, dict] = {}
        self._token_prices: Dict[str, float] = {}
        self._bids: Dict[str, Optional[float]] = {}  # token -> best bid, where not its price
        self._depth: Dict[str, float] = {}           # token -> shares per side, where limited

    # -- harness controls ----------------------------------------------------

    def list_market(self, ref: MarketRef, yes_price: float) -> None:
        record = {
            "condition_id": ref.condition_id or f"cond-{ref.yes_token_id}",
            "slug": ref.slug or f"slug-{ref.yes_token_id}",
            "yes_token": ref.yes_token_id,
            "no_token": ref.no_token_id or f"{ref.yes_token_id}-no",
            "closed": False,
            "winner": None,
        }
        self._markets[record["slug"]] = record
        self._markets[record["condition_id"]] = record
        self._token_prices[record["yes_token"]] = float(yes_price)
        self._token_prices[record["no_token"]] = round(1.0 - float(yes_price), 6)

    def set_price(self, ref: MarketRef, side: str, price: float) -> None:
        record = self._record(ref)
        token = record["no_token"] if normalize_side(side) == "NO" else record["yes_token"]
        self._token_prices[token] = float(price)

    def set_bid(self, ref: MarketRef, side: str, bid) -> None:
        """One side's best bid, apart from its price (None: no bids)."""
        record = self._record(ref)
        token = record["no_token"] if normalize_side(side) == "NO" else record["yes_token"]
        self._bids[token] = None if bid is None else float(bid)

    def limit_depth(self, ref: MarketRef, side: str, shares: float) -> None:
        """Only *shares* are on offer, and bid for, on that side's book."""
        record = self._record(ref)
        token = record["no_token"] if normalize_side(side) == "NO" else record["yes_token"]
        self._depth[token] = float(shares)

    def close_market(self, ref: MarketRef, winning_side: str) -> None:
        record = self._record(ref)
        record["closed"] = True
        record["winner"] = normalize_side(winning_side)

    def fail_position_reads(self) -> None:
        """Break the paper engine's portfolio read (its sqlite ledger)."""
        def down():
            raise RuntimeError("portfolio read is down")
        self.venue.engine.get_portfolio = down

    def restore_position_reads(self) -> None:
        del self.venue.engine.get_portfolio

    def _record(self, ref: MarketRef) -> dict:
        return self._markets[ref.slug or ref.condition_id or f"slug-{ref.yes_token_id}"]

    # -- PolymarketClient surface --------------------------------------------

    def get_market(self, slug_or_id: str):
        from pm_trader.models import Market, MarketNotFoundError

        record = self._markets.get(slug_or_id)
        if record is None:
            raise MarketNotFoundError(slug_or_id)
        if record["closed"]:
            yes_won = record["winner"] == "YES"
            prices = [1.0 if yes_won else 0.0, 0.0 if yes_won else 1.0]
        else:
            prices = [self._token_prices[record["yes_token"]], self._token_prices[record["no_token"]]]
        return Market(
            condition_id=record["condition_id"],
            slug=record["slug"],
            question=f"Question for {record['slug']}?",
            description="",
            outcomes=["Yes", "No"],
            outcome_prices=prices,
            tokens=[
                {"outcome": "Yes", "token_id": record["yes_token"]},
                {"outcome": "No", "token_id": record["no_token"]},
            ],
            active=not record["closed"],
            closed=record["closed"],
        )

    def get_order_book(self, token_id: str):
        from pm_trader.models import OrderBook, OrderBookLevel

        price = self._token_prices.get(token_id)
        if price is None:
            return OrderBook()
        depth = self._depth.get(token_id, _BOOK_DEPTH)
        level = OrderBookLevel(price=price, size=depth)
        bid = self._bids.get(token_id, price)
        bids = [] if bid is None else [OrderBookLevel(price=bid, size=depth)]
        return OrderBook(bids=bids, asks=[level])

    def get_midpoint(self, token_id: str) -> float:
        return float(self._token_prices.get(token_id, 0.0))

    def get_tick_size(self, token_id: str) -> float:
        return 0.01

    def close(self) -> None:
        pass


def make_paper_venue(data_dir: Path, starting_balance: float) -> Tuple[object, PmTraderMarketStub]:
    """A real PaperVenue (pm_trader + sqlite in data_dir) on a stubbed market."""
    from trading.paper_venue import PaperVenue

    stub = PmTraderMarketStub()
    venue = PaperVenue(data_dir=data_dir, starting_balance=starting_balance, market_api=stub)
    stub.venue = venue
    return venue, stub


def open_book_venue(cash: float = 1000.0):
    """A FakeVenue where every buy finds liquidity: it fills at the
    caller's price for any market, as if each were listed there. For tests
    about what the engine does around a fill, not about the fill itself."""
    from trading.fake_venue import FakeVenue

    class OpenBookVenue(FakeVenue):
        def buy(self, market, side, usd, price=None, log_func=None):
            if price and market.token_for(side) not in self._prices:
                self.set_price(market, side, price)
            return super().buy(market, side, usd, price=price, log_func=log_func)

    return OpenBookVenue(cash=cash)
