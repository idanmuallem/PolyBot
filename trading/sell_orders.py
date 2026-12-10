"""Selling: record only what actually sold.

A venue sale either lands there and then (paper) or rests on the book as a
GTC limit order (live), where accepted says nothing about filled. Every exit
sells through sell(); a resting order is kept in the Ledger (so it survives a
restart) and followed with settle() until its fill is known and it can fill
no further. Only then is the matched part recorded as a sale.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Callable, Optional

from trading.venue import SHARE_TOLERANCE, LimitOrder, order_is_done

# How long a sell order may rest before the engine cancels it and records
# whatever matched. The position is then free to be sold again, at the price
# of that tick.
SELL_GRACE = timedelta(minutes=5)
# A sell order still followed at this age is stuck: its cancel was refused or
# its fill is unreadable. Well past SELL_GRACE, so a tick has tried both.
SELL_STUCK_AFTER = 2 * SELL_GRACE

SOLD = "sold"
RESTING = "resting"
FAILED = "failed"


def _fully_matched(filled: Optional[float], ordered: float) -> bool:
    return filled is not None and filled > 0 and filled >= ordered - SHARE_TOLERANCE


def _age(order, now: datetime) -> timedelta:
    return now - datetime.fromisoformat(order.placed_at).replace(tzinfo=timezone.utc)


def awaiting_cash(order, now: datetime) -> bool:
    """Whether a followed sell order's cash is still expected. A stuck one's
    isn't, and nothing should wait for it."""
    return _age(order, now) < SELL_STUCK_AFTER


def sell(
    executor, ledger, log_func: Callable, *, token_id: str, shares: float, price: float,
    reason: str, at: str, entry_price: Optional[float] = None, side: Optional[str] = None,
    strategy: Optional[str] = None, market_name: Optional[str] = None,
) -> str:
    """Sell on the executor's active venue. SOLD: all of it sold and is in
    the Ledger. RESTING: an order is on the book and nothing is recorded yet.
    FAILED: refused. *at* is the Ledger time ("YYYY-MM-DD HH:MM:SS", UTC)."""
    venue = executor.venue
    placed = executor.sell_position(token_id, shares, price, log_func)
    if not placed:
        return FAILED
    details = dict(
        token_id=token_id, price=price, reason=reason, entry_price=entry_price,
        side=side, strategy=strategy, market_name=market_name,
    )
    if not isinstance(placed, LimitOrder):
        if ledger is not None:
            ledger.record_exit(shares=shares, venue=venue.name, at=at, **details)
        return SOLD
    if ledger is None:  # nowhere to follow it from: don't leave it resting
        venue.cancel_limit_order(placed, log_func=log_func)
        return RESTING

    order = ledger.add_sell_order(
        order_id=placed.id, venue=venue.name, shares=shares, placed_at=at, **details,
    )
    if _fully_matched(venue.poll_limit_orders([placed]).get(placed.id), order.shares):
        ledger.settle_sell_order(order, order.shares, at=at)
        return SOLD
    return RESTING


def settle(venue, ledger, order, now: datetime, log_func: Callable) -> Optional[float]:
    """Follow one resting sell order (a trading.ledger.SellOrder) of *venue*.

    A fully matched order is recorded at once. Otherwise it is left alone for
    SELL_GRACE, then cancelled and read again: shares can match before the
    cancel takes effect. Returns the shares recorded as sold (0.0 when none
    matched) once the order is done with, or None while it is still followed:
    inside the grace period, its fill unreadable, or its cancel refused."""
    handle = LimitOrder(id=order.order_id, token_id=order.token_id)
    filled = venue.poll_limit_orders([handle]).get(handle.id)
    cancelled = order.cancelled
    if not cancelled and not _fully_matched(filled, order.shares):
        if _age(order, now) < SELL_GRACE:
            return None
        cancelled = venue.cancel_limit_order(handle, log_func=log_func)
        if cancelled:  # not repeated: a venue may refuse to cancel twice
            ledger.mark_sell_order_cancelled(order)
        filled = venue.poll_limit_orders([handle]).get(handle.id)

    if filled is None or not order_is_done(venue, cancelled, filled, order.shares):
        return None
    sold = order.shares if _fully_matched(filled, order.shares) else float(filled)
    ledger.settle_sell_order(order, sold, at=now.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"))
    return sold
