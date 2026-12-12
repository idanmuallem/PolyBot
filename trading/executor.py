"""
Trade execution engine: order sizing, gating and logging on top of a Venue.

The executor trades on one Venue at a time (trading/venue.py): a PaperVenue
in Dry run, a ClobVenue in Live run. It never branches on the trading mode
itself: where the modes differ, the Venue says how (trading/venue.py).
"""

import asyncio
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional, Dict, Any, Callable, List

from core.models import MarketData, Position, PRICE_FLOOR, PRICE_CEILING
from core.trading_config import TradingConfig
from trading.venue import (
    SHARE_TOLERANCE, LimitOrder, MarketRef, SellFill, Venue, normalize_side, order_is_done, side_price,
    whole_cent_shares,
)


@dataclass(frozen=True)
class PlacedEntry:
    """A model entry the Venue accepted: the token bought (the NO token for
    a NO entry), at the side's price, for whole-cent shares of the bet.
    order_id is set when the buy rests on the book instead of filling at
    once: the engine follows that order until it knows what filled."""
    token_id: str
    side: str
    price: float
    shares: float
    order_id: Optional[str] = None  # the resting order, where the venue's buys rest (live)


def _with_asset_type(log_func: Callable, asset_type: str) -> Callable:
    """log_func, with the venue's order rows filed under *asset_type*."""
    def _log(level, _asset_type, token_id, payload):
        log_func(level, asset_type, token_id, payload)
    return _log


def _order_rows(log_func: Callable, asset_type: str, **defaults) -> Callable:
    """log_func for a venue's arbitrage order rows: filed under *asset_type*,
    with *defaults* (group_id, ...) in every payload unless the row sets them."""
    def _log(level, _asset_type, token_id, payload):
        log_func(level, asset_type, token_id, {**defaults, **payload})
    return _log


class TradeExecutor:
    """Gates, sizes and places trades on the active Venue.

    `venue` is the Venue traded on now. The pipeline owns which Venue that
    is and swaps it at a tick boundary (SequentialTradingPipeline
    ._apply_mode_request()): it hands the executor its own reference with
    trade_on(), so the executor holds no copy that could go stale. Until
    then (a bare executor, as in tests) it trades on the Venue it was built
    with.
    """

    def __init__(self, config: TradingConfig, venue: Venue, ledger=None):
        self.config = config
        # Ledger (trading/ledger.py): the record resting entries are settled
        # in. None (a bare test context) settles nothing.
        self.ledger = ledger
        self._active_venue: Callable[[], Venue] = lambda: venue

    def trade_on(self, active_venue: Callable[[], Venue]) -> None:
        """Trade on whatever Venue *active_venue()* returns at each call."""
        self._active_venue = active_venue

    @property
    def venue(self) -> Venue:
        return self._active_venue()

    # How long a resting entry order may rest before the engine cancels it
    # and keeps whatever filled.
    _UNFILLED_GRACE = timedelta(minutes=5)

    def settle_resting_entries(self, log_func: Callable, now: datetime) -> bool:
        """Settle the active Venue's entries whose order rests on the book
        (Ledger holdings with an order id: a live buy is a GTC limit order,
        accepted but not known to be filled) once the grace period is over.
        An arbitrage leg left unsettled gets no grace period: its order was
        never meant to keep resting.

        The order is cancelled first, then polled for what filled:
          nothing -> closed as unfilled (RECONCILE-UNFILLED, no P&L)
          part    -> kept at the filled shares (RECONCILE-PARTIAL)
          all     -> kept as recorded
        A cancel that fails, or a fill that can't be read, keeps the entry
        as it is; it is tried again next tick. The order id is in the
        Ledger, so entries opened before a restart are settled too. Only
        holdings on the active Venue are looked at, so a holding of the same
        token on another Venue is never touched. True if any holding changed.
        """
        if self.ledger is None:
            return False
        venue = self.venue
        changed = False
        for h in self.ledger.open_positions(venue=venue.name):
            if not h.order_id:
                continue
            if h.strategy != "arbitrage":
                opened = parse_utc(h.opened_at)
                if opened is None or now - opened < self._UNFILLED_GRACE:
                    continue
            try:
                outcome = self._settle_resting_entry(venue, h, log_func, now)
            except Exception as exc:
                log_func("SYNC-WARN", "Pipeline", h.token_id, {
                    "reason": "resting_entry_settle_failed", "order_id": h.order_id, "error": str(exc),
                })
                continue
            changed = changed or outcome in ("unfilled", "partial")
        return changed

    def _settle_resting_entry(self, venue, h, log_func, now: datetime) -> Optional[str]:
        order = LimitOrder(id=h.order_id, token_id=h.token_id)
        reason = "unsettled_arbitrage_leg" if h.strategy == "arbitrage" else "resting_entry_timeout"
        cancel_rows = lambda level, asset_type, token_id, payload: log_func(  # noqa: E731
            level, asset_type, token_id, {"reason": reason, **payload},
        )
        # An acknowledged cancel isn't repeated: the venue would answer that
        # there is nothing left to cancel.
        cancelled = h.order_cancelled or venue.cancel_limit_order(order, log_func=cancel_rows)
        filled = venue.poll_limit_orders([order]).get(order.id)
        if filled is None:
            return None  # fill unknown: keep, try again next tick
        filled = float(filled)
        ordered = self.ledger.ordered_shares(h.token_id, venue.name)
        if not order_is_done(venue, cancelled, filled, ordered):
            return None  # still resting, may fill more: keep, try again next tick
        fully = filled >= ordered - SHARE_TOLERANCE
        outcome = self.ledger.settle_entry_order(
            token_id=h.token_id, venue=venue.name, filled_shares=ordered if fully else filled,
            at=now.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        )
        if outcome == "unfilled":
            log_func("RECONCILE-UNFILLED", "Pipeline", h.token_id, {
                "venue": venue.name, "order_id": h.order_id, "shares": h.shares,
                "entry_price": h.entry_price, "opened_at": h.opened_at,
                "reason": "entry order cancelled with nothing filled",
            })
        elif outcome == "partial":
            log_func("RECONCILE-PARTIAL", "Pipeline", h.token_id, {
                "venue": venue.name, "order_id": h.order_id, "ordered_shares": ordered,
                "filled_shares": filled, "entry_price": h.entry_price,
                "reason": "entry order cancelled part filled",
            })
        return outcome

    def get_balance(self) -> float:
        """Deployable cash on the active venue."""
        return float(self.venue.cash())

    def get_open_positions(self) -> List[Position]:
        """Open positions on the active venue."""
        return self.venue.open_positions()

    def execute_trade(
        self,
        market: MarketRef,
        current_poly_price: float,
        bet_amount: float,
        asset_type: str,
        side: str,
        log_func: Callable,
    ) -> "bool | LimitOrder":
        """Buy *bet_amount* of *side* on the active venue.

        current_poly_price is the market's YES price; side picks which
        outcome is bought. Falsy unless the order landed: callers spend budget
        and trade count, and assume a position exists, when it is truthy. A
        venue whose buys rest on the book returns the resting LimitOrder (see
        Venue.buy())."""
        execution_side = normalize_side(side)
        try:
            placed = self.venue.buy(
                market, execution_side, bet_amount,
                price=side_price(current_poly_price, execution_side),
                log_func=_with_asset_type(log_func, asset_type),
            )
            return placed if isinstance(placed, LimitOrder) else bool(placed)
        except Exception as exc:
            logging.warning(f"[VENUE] Buy failed (non-fatal to pipeline): {exc}")
            return False

    def sell_position(
        self, token_id: str, shares: float, price: float, log_func: Callable,
        min_price: Optional[float] = None,
    ) -> "bool | SellFill | LimitOrder":
        """Sell an existing position on the active venue: what Venue.sell()
        answers, and False for anything else (a sale that kept failing used to
        be "sold" every tick, 6a06f35). Exits go through
        trading/sell_orders.py, which records what sold."""
        try:
            placed = self.venue.sell(
                token_id, shares, price=price, log_func=log_func, min_price=min_price,
            )
            return placed if isinstance(placed, (SellFill, LimitOrder)) else False
        except Exception as exc:
            logging.warning(f"[VENUE] Sell failed (non-fatal to pipeline): {exc}")
            return False

    # ------------------------------------------------------------------
    # Arbitrage group execution — limit orders + fill timeout (Phase 3)
    # ------------------------------------------------------------------

    async def _execute_limit_arbitrage_group(
        self, legs: List[Dict[str, Any]], timeout_seconds: float, log_func: Callable,
        asset_type: str, group_id: Optional[str],
    ) -> Dict[str, Any]:
        """Arbitrage execution via limit orders on self.venue: submit every
        leg, poll with a bounded async loop, then cancel every order and
        poll once more. That last figure is the leg's fill: shares can match
        between a poll and the cancel taking effect.

        A leg whose order may still be resting (see order_is_done(), or its
        status can't be read) is named in the result's "unsettled"
        {token_id: {"order_id", "cancelled"}}; its fill is the most seen so
        far. "cancelled" is what the venue answered to the cancel.

        The limit price is the raw scan-time leg["price"], no premium above
        it, on both venues, so paper's fill rate isn't systematically more
        lenient than live's for the same signal.

        The paper engine fills limit orders fill-and-kill per poll -- the
        first poll that finds ANY liquidity within a leg's limit price fills
        it (fully or partially) and closes that order -- so there polling
        mainly gives legs that haven't found ANY liquidity yet a chance for
        the book to move favorably before the timeout. On the CLOB, polling
        reads each resting order's matched size.
        """
        # On paper, polling advances every pending order on the venue, not
        # just this group's -- harmless since arbitrage legs are the only
        # limit orders placed, and groups are processed one at a time.
        orders: Dict[str, Optional[LimitOrder]] = {}
        reasons = self.venue.fill_reasons
        placement_rows = _order_rows(log_func, asset_type, group_id=group_id)

        for leg in legs:
            token_id = str(leg["token_id"])
            price = float(leg["price"])
            shares = float(leg["shares"])
            orders[token_id] = self.venue.place_limit_buy(
                MarketRef.from_leg(leg),
                str(leg.get("side", "YES")),
                float(leg.get("bet_amount_usd", shares * price)),
                limit_price=price,
                shares=shares,
                log_func=placement_rows,
            )

        fills: Dict[str, float] = {tid: 0.0 for tid in orders}
        poll_interval = max(0.01, min(1.0, timeout_seconds / 10.0)) if timeout_seconds > 0 else 0.0
        deadline = time.monotonic() + timeout_seconds

        placed = [order for order in orders.values() if order is not None]
        def _poll() -> Dict[Any, float]:
            """Raise each leg's fill to what its order reads now (matched
            shares never shrink, and an unreadable order says nothing)."""
            filled_by_order = self.venue.poll_limit_orders(placed)
            for token_id, order in orders.items():
                if order is not None and order.id in filled_by_order:
                    fills[token_id] = max(fills[token_id], float(filled_by_order[order.id]))
            return filled_by_order

        while True:
            _poll()
            if fills and all(filled > 0 for filled in fills.values()):
                break
            if time.monotonic() >= deadline:
                break
            await asyncio.sleep(poll_interval)

        # Cancel every order, filled or not: whatever is left of a part
        # filled one would otherwise keep resting. Cancelling one that
        # already filled doesn't retract the fill.
        cancel_reason = "basket_judged" if all(f > 0 for f in fills.values()) else "partial_fill_no_arb"
        cancel_rows = _order_rows(log_func, asset_type, reason=cancel_reason, group_id=group_id)
        cancelled = {order.id: self.venue.cancel_limit_order(order, log_func=cancel_rows) for order in placed}

        final = _poll()
        shares_by_token = {str(leg["token_id"]): float(leg["shares"]) for leg in legs}
        unsettled = {
            token_id: {"order_id": str(order.id), "cancelled": bool(cancelled[order.id])}
            for token_id, order in orders.items()
            if order is not None and not (
                order.id in final and order_is_done(
                    self.venue, cancelled[order.id], fills[token_id], shares_by_token[token_id],
                )
            )
        }
        for token_id, resting in unsettled.items():
            log_func("ORDER-UNSETTLED", asset_type, token_id, {
                "reason": "leg_order_may_still_be_resting",
                "group_id": group_id,
                **resting,
                "filled_so_far": fills[token_id],
            })

        unfilled = [tid for tid, filled in fills.items() if filled <= 0]

        if unfilled:
            for token_id in unfilled:
                log_func("REJECTED", asset_type, token_id, {
                    "reason": reasons.not_filled,
                    "group_id": group_id,
                    "timeout_seconds": timeout_seconds,
                })

            log_func("REJECTED", asset_type, group_id or "group", {
                "reason": "partial_fill_no_arb",
                "group_id": group_id,
                "unfilled": unfilled,
                "fills": fills,
            })

            return {
                "success": False, "arb_sets": 0, "fills": fills,
                "unfilled": unfilled, "surplus": {}, "unsettled": unsettled,
            }

        arb_sets = min(fills.values())
        surplus = {tid: round(filled - arb_sets, 4) for tid, filled in fills.items() if filled > arb_sets}

        log_func("ARBITRAGE-FILL", asset_type, group_id or "group", {
            "reason": reasons.all_filled,
            "group_id": group_id,
            "fills": fills,
            "arb_sets": arb_sets,
            "surplus": surplus,
        })

        fees = {token_id: self.venue.fill_fee(order, fills[token_id]) for token_id, order in orders.items()}
        return {
            "success": True, "arb_sets": arb_sets, "fills": fills,
            "unfilled": [], "surplus": surplus, "fees": fees, "unsettled": unsettled,
        }

    async def execute_arbitrage_group(
        self,
        legs: List[Dict[str, Any]],
        timeout_seconds: float,
        log_func: Callable,
    ) -> Dict[str, Any]:
        """Place limit orders for every leg of an arbitrage group, wait up
        to timeout_seconds for fills, cancel every order, then settle the
        group:

        - Every leg got >=1 fill: keep everything. The guaranteed
          arbitrage position size ("arb_sets") is the minimum fill count
          across all legs; surplus shares on the other legs are bonus
          directional exposure, not part of the guaranteed structure.
        - Any leg got 0 fills: no arbitrage exists, and the zero-fill
          leg(s) are reported.

        *legs* is `[{token_id, price, shares, side, ...}, ...]` — optional
        per-leg keys `bet_amount_usd`, `asset_type`, `no_token_id`, and
        `group_id` (read from the first leg) enrich logging.

        Legs are limit orders on the active venue (paper or live), capping
        the price paid per leg instead of walking the book as deep as it
        takes (real trade data showed 100% of this strategy's cost overhead
        was slippage from that walk).
        """
        if not legs:
            return {"success": False, "arb_sets": 0, "fills": {}, "unfilled": [], "surplus": {}}

        asset_type = str(legs[0].get("asset_type") or "Arbitrage")
        group_id = legs[0].get("group_id")

        return await self._execute_limit_arbitrage_group(
            legs, float(timeout_seconds), log_func, asset_type, group_id,
        )

    def evaluate_and_execute(
        self,
        market: MarketData,
        fair_value: float,
        ev: float,
        current_poly_price: float,
        bet_amount_usd: float,
        side: str,
        log_func: Callable,
    ) -> Optional[PlacedEntry]:
        """Gate on EV + price bounds, then fire the order. The PlacedEntry
        if the Venue accepted it, else None. Daily spend and trade-count
        limits are the Account's (Account.reserve()), checked by the caller
        before sizing."""
        asset_type = market.asset_type
        execution_side = normalize_side(side)

        market_ref = MarketRef.from_market(market)
        execution_token_id = market_ref.token_for(execution_side)
        execution_price = side_price(current_poly_price, execution_side)
        execution_fair_value = float(fair_value)
        if execution_side == "NO":
            execution_fair_value = 1.0 - float(fair_value)

        if ev < self.config.min_ev:
            return None

        if not self._validate_market(market, log_func):
            return None

        if execution_price < PRICE_FLOOR or execution_price > PRICE_CEILING:
            log_func("EXECUTION", asset_type, execution_token_id, {
                "reason": "entry price out of bounds",
                "side": execution_side,
                "execution_price": round(execution_price, 4),
                "price_floor": PRICE_FLOOR,
                "price_ceiling": PRICE_CEILING,
            })
            return None

        if execution_price <= 0:
            log_func("EXECUTION", asset_type, execution_token_id,
                     f"Invalid market price for execution: {execution_price}")
            return None

        shares = whole_cent_shares(bet_amount_usd, execution_price)
        if not shares or shares <= 0:
            log_func("EXECUTION", asset_type, execution_token_id,
                     f"Calculated zero shares for bet_amount_usd={bet_amount_usd}")
            return None

        log_func("AUTO-TRADE", asset_type, execution_token_id, {
            "market_price": execution_price,
            "fair_value": execution_fair_value,
            "ev": round(ev, 4),
            "bet_amount_usd": bet_amount_usd,
            "shares": shares,
            "side": execution_side,
        })

        executed = self.execute_trade(
            market=market_ref,
            current_poly_price=float(current_poly_price),
            bet_amount=bet_amount_usd,
            asset_type=asset_type,
            side=execution_side,
            log_func=log_func,
        )
        if not executed:
            return None
        return PlacedEntry(token_id=execution_token_id, side=execution_side,
                           price=execution_price, shares=shares,
                           order_id=str(executed.id) if isinstance(executed, LimitOrder) else None)

    def _validate_market(self, market: MarketData, log_func: Callable) -> bool:
        for field_name, field_value in [
            ("market_id", market.market_id),
            ("asset_type", market.asset_type),
            ("strike_price", market.strike_price),
            ("question", market.question),
        ]:
            if field_value is None:
                log_func("VALIDATE", "Market", "Unknown", f"Missing {field_name}")
                return False
        return True


def parse_utc(stamp: str) -> Optional[datetime]:
    """A Ledger time ("YYYY-MM-DD HH:MM:SS", UTC) as an aware datetime."""
    try:
        return datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None
