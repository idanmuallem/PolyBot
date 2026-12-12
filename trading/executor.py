"""
Trade execution engine: order sizing, gating and logging on top of a Venue.

The executor trades on one Venue at a time (trading/venue.py): a PaperVenue
in Dry run, a ClobVenue in Live run. It never branches on the trading mode
itself: where the modes differ, the Venue says how (trading/venue.py).
"""

import logging
from dataclasses import dataclass
from typing import Optional, Callable, List

from core.models import MarketData, Position, PRICE_FLOOR, PRICE_CEILING
from core.trading_config import TradingConfig
from trading.venue import (
    LimitOrder, MarketRef, SellFill, Venue, normalize_side, whole_cent_shares,
)


@dataclass(frozen=True)
class PlacedEntry:
    """A model entry that filled: the token bought (the NO token for a NO
    entry), at the side's Executable price (the buy's limit), for the
    shares the Venue filled, all or part of the order."""
    token_id: str
    side: str
    price: float
    shares: float

    @property
    def cost(self) -> float:
        """What the filled shares cost at the entry price, fees aside."""
        return self.shares * self.price


def _with_asset_type(log_func: Callable, asset_type: str) -> Callable:
    """log_func, with the venue's order rows filed under *asset_type*."""
    def _log(level, _asset_type, token_id, payload):
        log_func(level, asset_type, token_id, payload)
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

    def __init__(self, config: TradingConfig, venue: Venue):
        self.config = config
        self._active_venue: Callable[[], Venue] = lambda: venue

    def trade_on(self, active_venue: Callable[[], Venue]) -> None:
        """Trade on whatever Venue *active_venue()* returns at each call."""
        self._active_venue = active_venue

    @property
    def venue(self) -> Venue:
        return self._active_venue()

    def get_balance(self) -> float:
        """Deployable cash on the active venue."""
        return float(self.venue.cash())

    def get_open_positions(self) -> List[Position]:
        """Open positions on the active venue."""
        return self.venue.open_positions()

    def execute_trade(
        self,
        market: MarketRef,
        price: float,
        bet_amount: float,
        asset_type: str,
        side: str,
        log_func: Callable,
    ) -> float:
        """Buy *bet_amount* of *side* on the active venue, fill-and-kill,
        limited at *price* (that side's Executable price): the shares
        filled, 0.0 when nothing filled (see Venue.buy())."""
        execution_side = normalize_side(side)
        try:
            filled = self.venue.buy(
                market, execution_side, bet_amount,
                price=float(price),
                log_func=_with_asset_type(log_func, asset_type),
            )
            return max(0.0, float(filled or 0.0))
        except Exception as exc:
            logging.warning(f"[VENUE] Buy failed (non-fatal to pipeline): {exc}")
            return 0.0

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

    def evaluate_and_execute(
        self,
        market: MarketData,
        fair_value: float,
        ev: float,
        entry_price: float,
        bet_amount_usd: float,
        side: str,
        log_func: Callable,
    ) -> Optional[PlacedEntry]:
        """Gate on EV + price bounds, then fire a fill-and-kill order limited
        at *entry_price*, the Executable price of *side* the entry was judged
        on. The PlacedEntry for the shares that filled, None when none did.
        Daily spend and
        trade-count limits are the Account's (Account.reserve()), checked by
        the caller before sizing."""
        asset_type = market.asset_type
        execution_side = normalize_side(side)

        market_ref = MarketRef.from_market(market)
        execution_token_id = market_ref.token_for(execution_side)
        execution_price = float(entry_price)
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

        filled = self.execute_trade(
            market=market_ref,
            price=execution_price,
            bet_amount=bet_amount_usd,
            asset_type=asset_type,
            side=execution_side,
            log_func=log_func,
        )
        if filled <= 0:
            return None
        return PlacedEntry(token_id=execution_token_id, side=execution_side,
                           price=execution_price, shares=filled)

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

