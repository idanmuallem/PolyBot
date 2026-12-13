"""PaperVenue: the Venue adapter for paper trading, wrapping pm_trader.Engine.

Translates between the Venue port (MarketRef + side, token ids, PolyBot
Position) and pm_trader's slug/outcome API. Best-effort: an engine failure
is reported through each method's return value, never raised.

Construction needs a working pm_trader. Its data directory and starting
balance are passed in (see PaperVenue.for_wallet()); this module reads no
environment variables.

Fees: pm_trader's own fee formula isn't Polymarket's, so its rate is pinned
to zero and this venue debits the market's FeeSchedule (core/fees.py) from
paper cash on every fill.

Thread affinity: pm_trader.Engine opens its sqlite3 connection with the
library default check_same_thread=True and offers no override, so every
call on a PaperVenue must come from the thread that first used it (in
production, the engine loop's thread). Do not hand its methods to
asyncio.to_thread() or another worker thread.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from core.fees import FeeSchedule, fee_schedule_or_assumed
from core.models import Position
from trading.venue import (
    LimitOrder, MarketRef, PositionsUnavailable, Resolution, SellFill, log_paper_buy,
    log_paper_sell, most_fee_on_buy, normalize_side, report_resolution,
)

logger = logging.getLogger(__name__)

# Rate-limit the "no slug/condition_id" skip warning per token_id so a
# market missing these fields (a genuine edge case, not the common case)
# doesn't flood the logs every time the pipeline re-evaluates it.
_SKIP_WARNING_INTERVAL_SECONDS = 3600.0  # once per hour, per token


def paper_data_dir(trades_db_path: str) -> Path:
    """Where a wallet's paper engine lives: next to its trades.db. With the
    production default (/app/trades.db) that's /app/paper_trading, which the
    deploy volume mount targets (see deploy.yml)."""
    return Path(trades_db_path).parent / "paper_trading"


class PaperVenue:
    """Venue adapter over pm_trader.Engine.

    Maintains a token_id -> (slug, outcome) map, persisted next to the
    engine's data, so sell() can find the slug the engine needs, including
    after a restart.
    """

    name = "paper"
    settles_resolutions = True
    snapshots_equity = True

    def __init__(self, data_dir: Path, starting_balance: float, market_api: Any = None):
        """Open (or create) the paper account in *data_dir*.

        starting_balance only applies when the account is first created.
        market_api replaces pm_trader's network client (tests).
        Raises if pm_trader is unavailable or the engine can't open.
        """
        from pm_trader.engine import Engine

        path = Path(data_dir)
        path.mkdir(parents=True, exist_ok=True)
        self.engine = Engine(path)
        if market_api is not None:
            self.engine.api = market_api
        self.engine.api.get_fee_rate = lambda token_id: 0  # see "Fees" above

        try:
            self.engine.get_account()
        except Exception:
            self.engine.init_account(float(starting_balance))
            logger.info(f"[PAPER] Initialized paper account with ${float(starting_balance):.2f}")

        self._token_map: Dict[str, Tuple[str, str]] = {}  # token_id -> (slug, outcome)
        # token_id -> the schedule it was bought under, persisted with the
        # token map: a sale names only the token.
        self._fee_schedules: Dict[str, FeeSchedule] = {}
        self._skip_warned_at: Dict[str, float] = {}

        # Engine.get_portfolio() makes one live HTTP call per open position,
        # and open_positions() can be called many times per tick, so cache
        # briefly. Every mutation below invalidates it (phantom-sell fix).
        self._positions_cache: List[Position] = []
        self._positions_cache_at: float = 0.0
        self._positions_cache_current = False  # read since the last buy/sell
        self._positions_cache_ttl: float = 30.0  # seconds

        self._token_map_path = path / "token_map.json"
        self._load_token_map()
        logger.info(f"[PAPER] Paper trading engine ready at {path}")

    @classmethod
    def for_wallet(cls, ctx) -> "PaperVenue":
        """The paper venue for one wallet: data next to the wallet's
        trades.db, starting balance from its trading config."""
        return cls(
            data_dir=paper_data_dir(ctx.db_path),
            starting_balance=float(ctx.config.paper_balance_usd),
        )

    # ------------------------------------------------------------------
    # Venue port
    # ------------------------------------------------------------------

    def cash(self) -> float:
        try:
            return float(self.engine.get_account().cash)
        except Exception as exc:
            logger.warning(f"[PAPER] Failed to fetch balance: {exc}")
            return 0.0

    def open_positions(self) -> List[Position]:
        now = time.time()
        if (now - self._positions_cache_at) < self._positions_cache_ttl:
            return self._positions_cache

        try:
            portfolio = self.engine.get_portfolio()
        except Exception as exc:
            logger.warning(f"[PAPER] Failed to fetch portfolio: {exc}")
            # Stale data beats an empty list for TP/SL, but only data read
            # since the last buy/sell; otherwise say the read failed.
            if self._positions_cache_current:
                return self._positions_cache
            raise PositionsUnavailable(f"paper portfolio read failed: {exc}") from exc

        positions = []
        for p in portfolio:
            shares = float(p.get("shares", 0))
            if shares <= 0:
                continue

            avg_entry = float(p.get("avg_entry_price", 0))
            live_price = float(p.get("live_price", 0))
            current_value = float(p.get("current_value", 0))
            slug = str(p.get("market_slug", ""))
            outcome = str(p.get("outcome", ""))
            pnl_ratio = (live_price - avg_entry) / avg_entry if avg_entry > 0 else 0.0

            positions.append(Position(
                market_id=slug,
                token_id=self._token_for_position(slug, outcome),
                initial_price=avg_entry,
                current_price=live_price,
                shares=shares,
                value=current_value,
                pnl_ratio=pnl_ratio,
                side=outcome.upper(),
            ))

        self._positions_cache = positions
        self._positions_cache_at = now
        self._positions_cache_current = True
        return positions

    def buy(
        self, market: MarketRef, side: str, usd: float,
        price: Optional[float] = None, log_func: Optional[Callable] = None,
    ) -> float:
        """Fill-and-kill: spend up to *usd* on the asks at or below *price*
        (None: no limit); the shares bought, 0.0 when nothing filled.
        pm_trader's market buy has no price limit, so the amount is first
        capped at what the book offers within it."""
        log_paper_buy(log_func, market.token_for(side), normalize_side(side), usd, price)
        slug_or_id = self._slug_or_id(market, "skipping paper fill")
        if not slug_or_id:
            return 0.0
        outcome = normalize_side(side).lower()
        token = market.token_for(side)
        schedule = fee_schedule_or_assumed(market.fee_schedule, token)
        if float(usd) + most_fee_on_buy(schedule, usd) > self.cash():
            logger.warning(f"[PAPER] Buy failed for {slug_or_id} {outcome}: not enough cash for ${usd} plus fee")
            return 0.0

        try:
            amount = float(usd)
            if price is not None:
                pm_market = self.engine.api.get_market(slug_or_id)
                book = self.engine.api.get_order_book(pm_market.get_token_id(outcome))
                offered = sum(level.size * level.price for level in book.asks
                              if level.price <= float(price) + 1e-9)
                if offered <= 0:
                    return 0.0
                amount = min(amount, offered)
            result = self.engine.buy(slug_or_id, outcome, amount, order_type="fak")
        except Exception as exc:
            logger.warning(f"[PAPER] Buy failed for {slug_or_id} {outcome}: {exc}")
            return 0.0

        self._remember_token(token, slug_or_id, outcome, schedule)
        fee = self._charge_fee(token, result.trade.avg_price, result.trade.shares)
        self._invalidate_positions()
        logger.info(
            f"[PAPER] BUY {outcome.upper()} ${amount:.2f} -> "
            f"{result.trade.shares:.4f} shares @ ${result.trade.avg_price:.4f} "
            f"(fee=${fee:.4f}, slippage={result.trade.slippage:.1f}bps)"
        )
        return float(result.trade.shares)

    def sell(
        self, token_id: str, shares: float,
        price: Optional[float] = None, log_func: Optional[Callable] = None,
        min_price: Optional[float] = None,
    ) -> "SellFill | bool":
        """pm_trader's market sell has no price floor, so with *min_price*
        only as many shares are sold as the book bids at or above it."""
        log_paper_sell(log_func, str(token_id), shares, price)
        mapping = self._token_map.get(str(token_id))
        if not mapping:
            logger.warning(f"[PAPER] No slug mapping for token {token_id} -- skipping paper sell")
            return False
        slug_or_id, outcome = mapping

        try:
            quantity = float(shares)
            if min_price is not None:
                market = self.engine.api.get_market(slug_or_id)
                book = self.engine.api.get_order_book(market.get_token_id(outcome))
                depth = sum(level.size for level in book.bids if level.price >= min_price - 1e-9)
                if not market.closed and depth <= 0:
                    return SellFill(0.0, float(min_price))
                quantity = min(quantity, depth) if depth > 0 else quantity
            result = self.engine.sell(slug_or_id, outcome, quantity, order_type="fak")
        except Exception as exc:
            logger.warning(f"[PAPER] Sell failed for {slug_or_id} {outcome}: {exc}")
            return False

        # Without this, a caller reading positions right after the sale
        # (PortfolioManager's trailing refresh) sees the pre-sale snapshot
        # and sells the same, already-closed position again every tick.
        fee = self._charge_fee(str(token_id), result.trade.avg_price, result.trade.shares)
        self._invalidate_positions()
        logger.info(
            f"[PAPER] SELL {outcome.upper()} {result.trade.shares:.4f} shares -> "
            f"${result.trade.amount_usd:.2f} @ ${result.trade.avg_price:.4f} (fee=${fee:.4f})"
        )
        return SellFill(float(result.trade.shares), float(result.trade.avg_price))

    def best_bid(self, token_id: str) -> Optional[float]:
        """The highest bid on the token's live book, read the way sell()
        reads it. None for an unmapped token, a closed market, an empty
        book or a failed read."""
        mapping = self._token_map.get(str(token_id))
        if not mapping:
            return None
        slug_or_id, outcome = mapping
        try:
            market = self.engine.api.get_market(slug_or_id)
            if market.closed:
                return None
            book = self.engine.api.get_order_book(market.get_token_id(outcome))
            bids = [float(level.price) for level in (book.bids or [])]
        except Exception as exc:
            logger.warning(f"[PAPER] Order book read failed for {slug_or_id} {outcome}: {exc}")
            return None
        return max(bids) if bids else None

    def poll_limit_orders(self, orders: Sequence[LimitOrder]) -> Dict[Any, float]:
        """A paper sale reports what it sold at once (sell() never hands
        back an order), so there is no order here to read."""
        return {}

    def resolve_closed_markets(
        self,
        log_func: Optional[Callable] = None,
        on_resolved: Optional[Callable[[dict], Any]] = None,
    ) -> int:
        """Settle paper positions in closed markets. Returns count resolved.

        Each settled position goes to log_func/on_resolved via
        report_resolution() (trading/venue.py).
        """
        try:
            # pm_trader zeroes a position's shares when it resolves it, so
            # snapshot them first.
            shares_before = {
                (p.market_condition_id, p.outcome): float(p.shares)
                for p in self.engine.db.get_open_positions()
            }
            results = self.engine.resolve_all()
        except Exception as exc:
            logger.warning(f"[PAPER] resolve_all failed: {exc}")
            return 0

        if results:
            self._invalidate_positions()
        for r in results:
            logger.info(
                f"[PAPER] RESOLVED {r.position.market_slug} "
                f"{r.position.outcome} -> payout=${r.payout:.2f}"
            )
            report_resolution(self._resolution(r, shares_before), log_func, on_resolved)
        return len(results)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _slug_or_id(self, market: MarketRef, what: str) -> Optional[str]:
        slug_or_id = market.slug or market.condition_id
        if not slug_or_id:
            key = market.yes_token_id
            self._warn_now_and_then(key, f"[PAPER] No slug or condition_id for token {key} -- {what}")
        return slug_or_id

    def _warn_now_and_then(self, key: str, message: str) -> None:
        """Log *message* at most once per _SKIP_WARNING_INTERVAL_SECONDS per *key*."""
        now = time.time()
        if now - self._skip_warned_at.get(key, 0.0) >= _SKIP_WARNING_INTERVAL_SECONDS:
            self._skip_warned_at[key] = now
            logger.warning(message)

    def _charge_fee(self, token_id: str, price: float, shares: float) -> float:
        """Debit the fee on one fill from paper cash; return it."""
        schedule = fee_schedule_or_assumed(self._fee_schedules.get(token_id), token_id)
        fee = schedule.fee(price, shares)
        if fee:
            self.engine.db.update_cash(self.engine.get_account().cash - fee)
        return fee

    def _invalidate_positions(self) -> None:
        self._positions_cache_at = 0.0
        self._positions_cache_current = False

    def _remember_token(
        self, token_id: str, slug_or_id: str, outcome: str, schedule: FeeSchedule,
    ) -> None:
        self._token_map[str(token_id)] = (slug_or_id, outcome)
        self._fee_schedules[str(token_id)] = schedule
        self._save_token_map()

    def _token_for_position(self, slug: str, outcome: str) -> str:
        """Token id for an engine position, via the token map.

        A miss means the engine's own ledger has outlived this venue's map
        entry (most likely a token_map.json persistence gap around a
        restart). Return an explicitly broken id rather than the slug, so
        the position is visibly unsellable instead of looking normal while
        every sell attempt silently fails.
        """
        for tok, (s, o) in self._token_map.items():
            if o == outcome and s == slug:
                return tok

        self._warn_now_and_then(
            f"unmapped:{slug}:{outcome}",
            f"[PAPER] Open position {slug}/{outcome} has no _token_map "
            "entry -- it cannot be sold until this is resolved (see "
            "PaperVenue._token_for_position())",
        )
        return f"__unmapped__:{slug}:{outcome}"

    def _resolution(self, resolve_result, shares_before: dict) -> Resolution:
        position = resolve_result.position
        shares = shares_before.get(
            (position.market_condition_id, position.outcome), float(position.shares or 0.0),
        )
        return Resolution(
            token_id=self._token_for_position(position.market_slug, position.outcome),
            side=str(position.outcome or "").upper(),
            shares=shares,
            payout_price=(float(resolve_result.payout) / shares) if shares else 0.0,
            entry_price=float(position.avg_entry_price or 0.0),
            market_name=position.market_question or position.market_slug,
            realized_pnl=float(position.realized_pnl or 0.0),
        )


    def _load_token_map(self) -> None:
        if not self._token_map_path.exists():
            return
        try:
            with open(self._token_map_path, "r") as f:
                raw = json.load(f)
            if isinstance(raw, dict) and "tokens" in raw:
                self._token_map = {k: tuple(v) for k, v in raw.get("tokens", {}).items()}
                self._fee_schedules = {
                    k: FeeSchedule(*v) for k, v in raw.get("fee_schedules", {}).items()
                }
            else:
                # Legacy format: flat token -> [slug, outcome].
                self._token_map = {k: tuple(v) for k, v in raw.items()}
            logger.info(f"[PAPER] Loaded {len(self._token_map)} token mappings from disk")
        except Exception as exc:
            logger.warning(f"[PAPER] Failed to load token map: {exc}")
            self._token_map = {}

    def _save_token_map(self) -> None:
        try:
            with open(self._token_map_path, "w") as f:
                json.dump({
                    "tokens": self._token_map,
                    "fee_schedules": {
                        k: [s.rate, s.exponent] for k, s in self._fee_schedules.items()
                    },
                }, f)
        except Exception as exc:
            logger.warning(f"[PAPER] Failed to save token map: {exc}")
