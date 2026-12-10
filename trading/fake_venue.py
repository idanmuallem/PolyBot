"""FakeVenue: an in-memory Venue for tests.

Behaves like PaperVenue through the Venue port (see the shared contract in
tests/unit/test_venue_contract.py): fills at the listed price with no
slippage, charges each market's fee schedule, refuses what it can't fill,
and settles closed markets.

Exchange controls for tests: list_market(), set_price(), close_market(),
limit_depth(),
fail_position_reads() / restore_position_reads().

Resting buys (the live CLOB's behaviour, for tests of the engine around
it): after rest_buys(), buy() places a resting order and returns it
instead of filling. fill_resting() fills part or all of one;
fail_cancels() / restore_cancels() make cancels fail. `cancelled` lists
the order ids cancelled. cancel_on_exchange() takes an order off the book
without the engine asking.

Resting sells (live again): after rest_sells(), sell() places a resting
order and returns it; the same fill_resting() and cancel controls apply.

Resting limit buys: after rest_limit_buys(), a limit order on that token
stays on the book part filled (the live CLOB) instead of filling and
closing (paper); fail_order_reads() / restore_order_reads() make order
statuses unreadable.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

from core.fees import fee_schedule_or_assumed
from core.models import Position
from trading.venue import (
    FillReasons, LimitOrder, MarketRef, PositionsUnavailable, Resolution, log_paper_buy,
    log_paper_sell, log_placement_failed, most_fee_on_buy, normalize_side, report_resolution,
)

MIN_ORDER_USD = 1.0  # same floor pm_trader enforces


@dataclass
class _Resting:
    """An order resting on the book (rest_buys(), rest_sells())."""
    market: MarketRef
    side: str
    shares: float
    price: float
    filled: float = 0.0
    open: bool = True
    arbitrage: bool = False      # placed with place_limit_buy()
    selling: bool = False        # a sell order
    at_poll: float = 0.0         # shares that match at the next poll
    at_cancel: float = 0.0       # shares that match as the cancel arrives
    cancelled_by_exchange: bool = False


@dataclass
class _Holding:
    market: MarketRef
    side: str
    shares: float
    cost: float
    arbitrage: bool = False


class FakeVenue:
    name = "paper"
    fill_reasons = FillReasons()
    settles_resolutions = True
    snapshots_equity = True
    fills_and_kills = True

    def __init__(self, cash: float = 1000.0) -> None:
        self._cash = float(cash)
        self._prices: Dict[str, float] = {}           # token -> price per share
        self._markets: Dict[str, MarketRef] = {}      # token -> market
        self._winners: Dict[MarketRef, str] = {}      # closed market -> winning side
        self._holdings: Dict[str, _Holding] = {}      # token -> holding
        self._pending: Dict[int, dict] = {}           # order id -> order
        self._order_ids = itertools.count(1)
        self._positions_readable = True
        self._rest_buys = False
        self._rest_sells: Optional[tuple] = None      # (at_poll, at_cancel)
        self._resting: Dict[str, _Resting] = {}       # order id -> resting buy
        self._cancels_fail = False
        self._order_reads_fail = False
        self._resting_limits: Dict[str, tuple] = {}   # token -> (at_poll, at_cancel)
        self._depth: Dict[str, float] = {}            # token -> shares a limit order can get
        self.cancelled: List[Any] = []                # order ids cancelled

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

    def close_market(self, market: MarketRef, winning_side: str) -> None:
        self._winners[market] = normalize_side(winning_side)

    def limit_depth(self, market: MarketRef, side: str, shares: float) -> None:
        """Only *shares* are on offer to a limit order: it fills that much
        at most and is then closed (fill-and-kill, as paper)."""
        self._depth[market.token_for(side)] = float(shares)

    def rest_limit_buys(self, market: MarketRef, side: str, matched: float, at_cancel: float = 0.0) -> None:
        """A limit buy of this token rests on the book: *matched* shares
        match at the first poll, and *at_cancel* more as the cancel arrives,
        before it takes effect."""
        self._resting_limits[market.token_for(side)] = (float(matched), float(at_cancel))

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

    def rest_buys(self) -> None:
        """From now on buy() rests on the book, as a live GTC order does."""
        self._rest_buys = True

    def rest_sells(self, matched: float = 0.0, at_cancel: float = 0.0) -> None:
        """From now on sell() rests on the book: *matched* shares of each
        order match at its first poll, and *at_cancel* more as the cancel
        arrives."""
        self._rest_sells = (float(matched), float(at_cancel))

    def fill_resting(self, order: LimitOrder, shares: float) -> None:
        """*shares* of a resting order match (nothing, once it's cancelled)."""
        resting = self._resting[order.id]
        if not resting.open:
            return
        shares = min(float(shares), resting.shares - resting.filled)
        if resting.selling:
            self._take_from_holding(order.token_id, shares, resting.price)
        else:
            self._add_holding(resting.market, resting.side, shares, shares * resting.price, resting.arbitrage)
            self._cash -= shares * resting.price
        resting.filled += shares
        if resting.filled >= resting.shares - 1e-9:
            resting.open = False

    def cancel_on_exchange(self, order_id: str) -> None:
        """The exchange takes a resting order off the book itself, as the
        live CLOB does when its market resolves."""
        resting = self._resting[order_id]
        resting.open = False
        resting.cancelled_by_exchange = True

    def resting_order_ids(self) -> List[Any]:
        return [order_id for order_id, r in self._resting.items() if r.open]

    def fail_cancels(self) -> None:
        self._cancels_fail = True

    def restore_cancels(self) -> None:
        self._cancels_fail = False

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
                live_ev=pnl_ratio,
            ))
        return positions

    def buy(self, market: MarketRef, side: str, usd: float, price=None, log_func=None):
        log_paper_buy(log_func, market.token_for(side), normalize_side(side), usd, price)
        if self._rest_buys:
            return self._rest_buy(market, side, float(usd), price)
        return self._fill_buy(market, side, float(usd), max_price=None, arbitrage=False) > 0

    def sell(self, token_id: str, shares: float, price=None, log_func=None):
        log_paper_sell(log_func, str(token_id), shares, price)
        limit_price = price
        holding = self._holdings.get(str(token_id))
        price = self._prices.get(str(token_id))
        shares = float(shares)
        if holding is None or price is None or shares <= 0 or shares > holding.shares + 1e-9:
            return False
        if self._market_closed(holding.market):
            return False
        if self._rest_sells is not None:
            order_id = f"rest-{next(self._order_ids)}"
            at_poll, at_cancel = self._rest_sells
            self._resting[order_id] = _Resting(
                market=holding.market, side=holding.side, shares=shares,
                price=float(limit_price or price), selling=True, at_poll=at_poll, at_cancel=at_cancel,
            )
            return LimitOrder(id=order_id, token_id=str(token_id))
        self._take_from_holding(str(token_id), shares, price)
        return True

    def _take_from_holding(self, token_id: str, shares: float, price: float) -> None:
        holding = self._holdings[token_id]
        proceeds = shares * price
        schedule = fee_schedule_or_assumed(holding.market.fee_schedule, str(token_id))
        self._cash += proceeds - schedule.fee(price, shares)
        remaining = holding.shares - shares
        if remaining <= 1e-9:
            del self._holdings[str(token_id)]
        else:
            holding.cost *= remaining / holding.shares
            holding.shares = remaining
        self.fills.append(("sell", str(token_id), shares, proceeds))

    def place_limit_buy(
        self, market: MarketRef, side: str, usd: float, limit_price: float,
        shares: Optional[float] = None, log_func: Optional[Callable] = None,
    ) -> Optional[LimitOrder]:
        if float(usd) < MIN_ORDER_USD or not (0 < float(limit_price) < 1):
            log_placement_failed(log_func, market.token_for(side), "limit_order_placement_failed")
            return None
        token = market.token_for(side)
        if token in self._resting_limits:
            at_poll, at_cancel = self._resting_limits[token]
            order_id = f"rest-{next(self._order_ids)}"
            self._resting[order_id] = _Resting(
                market=market, side=normalize_side(side),
                shares=float(shares) if shares else float(usd) / float(limit_price),
                price=float(limit_price), arbitrage=True, at_poll=at_poll, at_cancel=at_cancel,
            )
        else:
            order_id = next(self._order_ids)
            self._pending[order_id] = {
                "market": market, "side": normalize_side(side),
                "usd": float(usd), "limit_price": float(limit_price),
            }
        return LimitOrder(id=order_id, token_id=token, details={
            "limit_price": float(limit_price),
            "fee_schedule": fee_schedule_or_assumed(market.fee_schedule, token),
        })

    def poll_limit_orders(self, orders: Sequence[LimitOrder]) -> Dict[Any, float]:
        for order_id, pending in list(self._pending.items()):
            filled = self._fill_buy(
                pending["market"], pending["side"], pending["usd"],
                max_price=pending["limit_price"], arbitrage=True,
            )
            if filled > 0:
                del self._pending[order_id]
        shares_by_order: Dict[Any, float] = {}
        for order in orders:
            resting = self._resting.get(order.id)
            if resting is not None:
                self.fill_resting(order, resting.at_poll)
                resting.at_poll = 0.0
                shares_by_order[order.id] = resting.filled
            else:
                holding = self._holdings.get(order.token_id)
                shares_by_order[order.id] = holding.shares if holding else 0.0
        return {} if self._order_reads_fail else shares_by_order

    def cancel_limit_order(self, order: LimitOrder, log_func: Optional[Callable] = None) -> bool:
        if self._cancels_fail:
            return False
        resting = self._resting.get(order.id)
        if resting is not None:
            if resting.cancelled_by_exchange:
                return True
            self.fill_resting(order, resting.at_cancel)
            resting.at_cancel = 0.0
            if not resting.open:
                return False
            resting.open = False
            self.cancelled.append(order.id)
            return True
        return self._pending.pop(order.id, None) is not None

    def fill_fee(self, order: LimitOrder, shares: float) -> float:
        return order.details["fee_schedule"].fee(order.details["limit_price"], shares)

    def resolve_closed_markets(
        self,
        resolve_arbitrage: bool = True,
        log_func: Optional[Callable] = None,
        on_resolved: Optional[Callable[[dict], Any]] = None,
    ) -> int:
        resolved = 0
        for token, holding in list(self._holdings.items()):
            winner = self._winners.get(holding.market)
            if winner is None or (holding.arbitrage and not resolve_arbitrage):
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

    def _rest_buy(self, market: MarketRef, side: str, usd: float, price) -> Optional[LimitOrder]:
        token = market.token_for(side)
        price = float(price) if price else self._prices.get(token)
        if not price or price <= 0 or usd < MIN_ORDER_USD or usd > self._cash + 1e-9:
            return None
        order_id = f"rest-{next(self._order_ids)}"
        self._resting[order_id] = _Resting(
            market=market, side=normalize_side(side), shares=usd / price, price=price,
        )
        return LimitOrder(id=order_id, token_id=token)

    def _add_holding(self, market: MarketRef, side: str, shares: float, usd: float, arbitrage: bool) -> None:
        token = market.token_for(side)
        holding = self._holdings.get(token)
        if holding is None:
            self._holdings[token] = _Holding(
                market=market, side=normalize_side(side), shares=shares, cost=usd, arbitrage=arbitrage,
            )
        else:
            holding.shares += shares
            holding.cost += usd
            holding.arbitrage = holding.arbitrage or arbitrage

    def _fill_buy(
        self, market: MarketRef, side: str, usd: float, max_price: Optional[float], arbitrage: bool,
    ) -> float:
        token = market.token_for(side)
        price = self._prices.get(token)
        if price is None or price <= 0 or self._market_closed(market):
            return 0.0
        if max_price is not None and price > max_price:
            return 0.0
        schedule = fee_schedule_or_assumed(market.fee_schedule, token)
        if usd < MIN_ORDER_USD or usd + most_fee_on_buy(schedule, usd) > self._cash + 1e-9:
            return 0.0
        shares = usd / price
        if arbitrage and token in self._depth:
            shares = min(shares, self._depth[token])
            usd = shares * price
        self._cash -= usd + schedule.fee(price, shares)
        self._add_holding(market, side, shares, usd, arbitrage)
        self.fills.append(("buy", token, shares, usd))
        return shares
