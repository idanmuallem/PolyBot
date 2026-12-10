"""Selling: record only what actually sold.

Every exit sells through sell(): a fill-and-kill order down to a price floor,
so nothing is left resting on any venue. Usually the venue says at once what
sold. When it can't yet (live: the order status is unreadable), the order is
kept in the Ledger (so it survives a restart) and read again with settle()
until its fill is known.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional

from trading.venue import SHARE_TOLERANCE, LimitOrder, SellFill

# How far under the price seen a sale may go. A stop-loss gives up more to get
# out; any other exit would rather try again on a later tick.
_STOP_LOSS_SLIPPAGE = 0.10
_SLIPPAGE = 0.03

# A sell order still unread at this age is stuck: it is still followed, but
# raising cash stops waiting for it.
SELL_STUCK_AFTER = timedelta(minutes=10)

SOLD = "sold"          # all of it
PARTIAL = "partial"    # some of it; the rest is still held
UNSOLD = "unsold"      # no bid at or above the floor
PENDING = "pending"    # accepted, fill not yet known
FAILED = "failed"      # refused


@dataclass(frozen=True)
class SaleResult:
    status: str
    shares: float = 0.0           # recorded as sold
    price: Optional[float] = None  # per share, what they were recorded at


def floor_price(price: float, reason: str) -> float:
    """The lowest per-share price this exit accepts, in whole cents."""
    slippage = _STOP_LOSS_SLIPPAGE if reason == "STOP-LOSS" else _SLIPPAGE
    return max(0.01, math.floor(round(float(price) * (1.0 - slippage) * 100.0, 6)) / 100.0)


def _recorded_shares(filled: float, ordered: float) -> float:
    """All of *ordered* when the fill is within rounding of it."""
    if filled > 0 and filled >= ordered - SHARE_TOLERANCE:
        return ordered
    return max(0.0, float(filled))


def awaiting_cash(order, now: datetime) -> bool:
    """Whether an unread sell order's cash is still expected. A stuck one's
    isn't, and nothing should wait for it."""
    placed_at = datetime.fromisoformat(order.placed_at).replace(tzinfo=timezone.utc)
    return now - placed_at < SELL_STUCK_AFTER


def sell(
    executor, ledger, log_func: Callable, *, token_id: str, shares: float, price: float,
    reason: str, at: str, entry_price: Optional[float] = None, side: Optional[str] = None,
    strategy: Optional[str] = None, market_name: Optional[str] = None,
) -> SaleResult:
    """Sell on the executor's active venue and record what sold. *price* is
    the per-share price seen; *at* the Ledger time ("YYYY-MM-DD HH:MM:SS",
    UTC)."""
    venue = executor.venue
    answer = executor.sell_position(
        token_id, shares, price, log_func, min_price=floor_price(price, reason),
    )
    details = dict(
        token_id=token_id, reason=reason, entry_price=entry_price,
        side=side, strategy=strategy, market_name=market_name,
    )
    if isinstance(answer, LimitOrder):
        if ledger is not None:
            ledger.add_sell_order(
                order_id=answer.id, venue=venue.name, shares=shares,
                price=answer.details.get("price") or price, placed_at=at, **details,
            )
        return SaleResult(PENDING)
    if not isinstance(answer, SellFill):
        return SaleResult(FAILED)

    sold = _recorded_shares(answer.shares, shares)
    if sold <= 0:
        return SaleResult(UNSOLD)
    sold_at = price if answer.price is None else answer.price
    if ledger is not None:
        ledger.record_exit(shares=sold, price=sold_at, venue=venue.name, at=at, **details)
    return SaleResult(SOLD if sold >= shares else PARTIAL, sold, sold_at)


def settle(venue, ledger, order, at: str) -> Optional[float]:
    """Read one unread sell order (a trading.ledger.SellOrder) of *venue*. It
    was fill-and-kill, so a fill that can be read is final: record it and
    return the shares sold (0.0 for none). None while it still can't be."""
    handle = LimitOrder(id=order.order_id, token_id=order.token_id)
    filled = venue.poll_limit_orders([handle]).get(handle.id)
    if filled is None:
        return None
    sold = _recorded_shares(filled, order.shares)
    ledger.settle_sell_order(order, sold, at=at)
    return sold
