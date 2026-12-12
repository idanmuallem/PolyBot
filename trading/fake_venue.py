"""FakeVenue: an in-memory Venue for tests.

Behaves like PaperVenue through the Venue port (see the shared contract in
tests/unit/test_venue_contract.py): fills at the listed price with no
slippage, charges each market's fee schedule, refuses what it can't fill,
and settles closed markets.

Exchange controls for tests: list_market(), set_price(), set_bid(),
close_market(), limit_depth(),
fail_position_reads() / restore_position_reads().

Buys are fill-and-kill up to the caller's limit price and sells down to
min_price; limit_depth() caps what either takes. While order reads fail
(fail_order_reads() / restore_order_reads()), sell() returns the order
instead of what it sold.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

from core.fees import fee_schedule_or_assumed
from core.models import Position
from trading.venue import (
    LimitOrder, MarketRef, PositionsUnavailable, Resolution, log_paper_buy,
    log_paper_sell, most_fee_on_buy, normalize_side, report_resolution, SellFill,
)

MIN_ORDER_USD = 1.0  # same floor pm_trader enforces


@dataclass
class _Holding:
    market: MarketRef
    side: str
    shares: float
    cost: float


class FakeVenue:
    name = "paper"
    settles_resolutions = True
    snapshots_equity = True

    def __init__(self, cash: float = 1000.0) -> None:
        self._cash = float(cash)
        self._prices: Dict[str, float] = {}           # token -> price per share
        self._bids: Dict[str, Optional[float]] = {}   # token -> best bid, where not its price
        self._markets: Dict[str, MarketRef] = {}      # token -> market
        self._winners: Dict[MarketRef, str] = {}      # closed market -> winning side
        self._holdings: Dict[str, _Holding] = {}      # token -> holding
        self._order_ids = itertools.count(1)
        self._positions_readable = True
        self._order_reads_fail = False
        self._sales: Dict[str, float] = {}            # sale order id -> shares sold
        self._depth: Dict[str, float] = {}            # token -> shares an order can get

        # Every buy/sell that landed, in order: (op, token_id, shares, usd).
        self.fills: List[tuple] = []

    # -- exchange controls (tests only) -------------------------------------

    def list_market(self, market: MarketRef, yes_price: float) -> None:
        self.set_price(market, "YES", yes_price)
        self.set_price(market, "NO", round(1.0 - float(yes_price), 6))

    def set_price(self, market: MarketRef, side: str, price: float) -> None:
        token = market.token_for(side)
        self._prices[token] = float(price)
        self._markets[token] = market

    def set_bid(self, market: MarketRef, side: str, bid: Optional[float]) -> None:
        """One side's best bid, apart from its price (the mark); None: the
        book has no bids. Sales fill at the bid."""
        token = market.token_for(side)
        self._bids[token] = None if bid is None else float(bid)
        self._markets[token] = market

    def close_market(self, market: MarketRef, winning_side: str) -> None:
        self._winners[market] = normalize_side(winning_side)

    def limit_depth(self, market: MarketRef, side: str, shares: float) -> None:
        """Only *shares* are there to be taken, by a buy or a sale: either
        fills that much at most and is then closed (fill-and-kill)."""
        self._depth[market.token_for(side)] = float(shares)

    def fail_order_reads(self) -> None:
        """Order statuses can't be read until restore_order_reads()."""
        self._order_reads_fail = True

    def restore_order_reads(self) -> None:
        self._order_reads_fail = False

    def fail_position_reads(self) -> None:
        """Positions can't be read until restore_position_reads() (an outage)."""
        self._positions_readable = False

    def restore_position_reads(self) -> None:
        self._positions_readable = True

    # -- Venue port ---------------------------------------------------------

    def cash(self) -> float:
        return self._cash

    def open_positions(self) -> List[Position]:
        if not self._positions_readable:
            raise PositionsUnavailable("positions read is down")
        positions = []
        for token, h in self._holdings.items():
            avg = h.cost / h.shares if h.shares else 0.0
            price = self._prices.get(token, avg)
            pnl_ratio = (price - avg) / avg if avg > 0 else 0.0
            positions.append(Position(
                market_id=h.market.condition_id or h.market.slug or h.market.yes_token_id,
                token_id=token,
                initial_price=avg,
                current_price=price,
                shares=h.shares,
                value=h.shares * price,
                pnl_ratio=pnl_ratio,
                side=h.side,
            ))
        return positions

    def buy(self, market: MarketRef, side: str, usd: float, price=None, log_func=None) -> float:
        log_paper_buy(log_func, market.token_for(side), normalize_side(side), usd, price)
        return self._fill_buy(market, side, float(usd), limit=price)

    def sell(self, token_id: str, shares: float, price=None, log_func=None, min_price=None):
        log_paper_sell(log_func, str(token_id), shares, price)
        token_id = str(token_id)
        holding = self._holdings.get(token_id)
        bid = self._bid(token_id)
        shares = float(shares)
        if holding is None or bid is None or shares <= 0 or shares > holding.shares + 1e-9:
            return False
        if self._market_closed(holding.market):
            return False
        if min_price is not None and bid < min_price - 1e-9:
            return SellFill(0.0, min_price)
        market = holding.market
        shares = min(shares, self._depth.get(token_id, shares))
        proceeds = shares * bid
        schedule = fee_schedule_or_assumed(market.fee_schedule, token_id)
        self._cash += proceeds - schedule.fee(bid, shares)
        remaining = holding.shares - shares
        if remaining <= 1e-9:
            del self._holdings[token_id]
        else:
            holding.cost *= remaining / holding.shares
            holding.shares = remaining
        self.fills.append(("sell", token_id, shares, proceeds))
        if not self._order_reads_fail:
            return SellFill(shares, bid)
        order_id = f"sale-{next(self._order_ids)}"
        self._sales[order_id] = shares
        return LimitOrder(id=order_id, token_id=token_id, details={"price": bid})

    def best_bid(self, token_id: str) -> Optional[float]:
        market = self._markets.get(str(token_id))
        if market is None or self._market_closed(market):
            return None
        return self._bid(str(token_id))

    def poll_limit_orders(self, orders: Sequence[LimitOrder]) -> Dict[Any, float]:
        if self._order_reads_fail:
            return {}
        return {order.id: self._sales.get(order.id, 0.0) for order in orders}

    def resolve_closed_markets(
        self,
        log_func: Optional[Callable] = None,
        on_resolved: Optional[Callable[[dict], Any]] = None,
    ) -> int:
        resolved = 0
        for token, holding in list(self._holdings.items()):
            winner = self._winners.get(holding.market)
            if winner is None:
                continue
            payout_price = 1.0 if holding.side == winner else 0.0
            payout = holding.shares * payout_price
            self._cash += payout
            del self._holdings[token]
            resolved += 1
            report_resolution(Resolution(
                token_id=token,
                side=holding.side,
                shares=holding.shares,
                payout_price=payout_price,
                entry_price=holding.cost / holding.shares if holding.shares else 0.0,
                market_name=holding.market.slug or token,
                realized_pnl=payout - holding.cost,
            ), log_func, on_resolved)
        return resolved

    # -- internals ----------------------------------------------------------

    def _market_closed(self, market: MarketRef) -> bool:
        return market in self._winners

    def _bid(self, token: str) -> Optional[float]:
        """The token's best bid: set_bid()'s, else its price."""
        if token in self._bids:
            return self._bids[token]
        return self._prices.get(token)

    def _add_holding(self, market: MarketRef, side: str, shares: float, usd: float) -> None:
        token = market.token_for(side)
        holding = self._holdings.get(token)
        if holding is None:
            self._holdings[token] = _Holding(
                market=market, side=normalize_side(side), shares=shares, cost=usd,
            )
        else:
            holding.shares += shares
            holding.cost += usd

    def _fill_buy(self, market: MarketRef, side: str, usd: float, limit: Optional[float]) -> float:
        """Shares bought: at the listed price when it is within *limit*
        (None: no limit), as many as the depth allows; 0.0 otherwise."""
        token = market.token_for(side)
        price = self._prices.get(token)
        if price is None or price <= 0 or self._market_closed(market):
            return 0.0
        if limit is not None and price > float(limit) + 1e-9:
            return 0.0
        schedule = fee_schedule_or_assumed(market.fee_schedule, token)
        if usd < MIN_ORDER_USD or usd + most_fee_on_buy(schedule, usd) > self._cash + 1e-9:
            return 0.0
        shares = min(usd / price, self._depth.get(token, usd / price))
        if shares <= 0:
            return 0.0
        usd = shares * price
        self._cash -= usd + schedule.fee(price, shares)
        self._add_holding(market, side, shares, usd)
        self.fills.append(("buy", token, shares, usd))
        return shares
