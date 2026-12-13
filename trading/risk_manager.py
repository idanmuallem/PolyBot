import time
from datetime import datetime, timezone
from typing import List, Optional

from core.fees import ASSUMED_FEE_SCHEDULE
from store import writer as store_writer

from trading import sell_orders
from trading.correlation import CorrelationTracker
from trading.gate import MAX_EXIT_ATTEMPTS, Gate, Ok
from trading.venue import PositionsUnavailable


class PortfolioManager:
    def __init__(self, bridge, executor, config, hunter=None, db_path: Optional[str] = None, ledger=None,
                 gate=None, account=None, venues=None, clock=None):
        self.bridge = bridge
        self.executor = executor
        self.hunter = hunter
        self.db_path = db_path  # this wallet's trades.db — no guessing, the caller (WalletContext) owns it
        # Ledger (trading/ledger.py): every confirmed sale and expiry made
        # here is recorded in it exactly once. None = not recording.
        self.ledger = ledger
        # UTC clock (callable) for Ledger times: pass the same day clock the
        # pipeline gets (SequentialTradingPipeline(clock=...)). Default: UTC now.
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        # Account (trading/account.py): the single source of cash. Sales
        # here never adjust cash themselves; free_up_capital re-reads it
        # after each sale. None (a bare test context) reads the Venue.
        self.account = account
        # Every Venue this wallet can trade on, by name; closed markets and
        # unread sells are settled on all of them. None: the executor's
        # active Venue only.
        self.venues = venues
        self._last_resolve_check_at = 0.0
        self.take_profit_pct = float(config.take_profit_pct)
        self.stop_loss_pct = float(config.stop_loss_pct)
        # Opportunity swap margin: the candidate's EV must beat a held
        # position's hold EV by this much for the position to be sold.
        self.min_improvement = float(config.min_improvement)

        # Correlation exposure (see trading/correlation.py) — used both to
        # log correlation_exposure on new candidates and to feed the
        # dashboard's correlation matrix visualization.
        self.correlation_tracker = CorrelationTracker(config=config)
        self._last_snapshot_at: float = 0.0

        # Exit eligibility (attempt cap) and the post-exit cooldown live in
        # the Gate (trading/gate.py). Every exit path here asks
        # gate.can_exit before selling and reports the outcome; the pipeline
        # asks the same Gate before entering.
        self.gate = gate if gate is not None else Gate(ledger, venue_name_fn=self._venue_name, clock=self.clock)

    def refresh_positions(self):
        """Re-read the open positions risk works from (bridge.current_portfolio)
        from the active Venue. Their value, unrealized P&L and cash are the
        Account's (trading/account.py). While the Venue can't read them
        (PositionsUnavailable), the last list read is kept."""
        try:
            positions = self.executor.get_open_positions()
        except PositionsUnavailable:
            return
        self.bridge.current_portfolio = positions
        # Mark-to-market snapshot where nothing else records the equity (Dry run)
        if self.executor.venue.snapshots_equity:
            now = time.time()
            if now - self._last_snapshot_at >= 180.0:
                cash = self.executor.get_balance()
                positions_value = sum(float(getattr(p, "value", 0.0) or 0.0) for p in positions)
                if self.db_path:
                    store_writer.insert_paper_snapshot(self.db_path, cash, positions_value)
                self._last_snapshot_at = now

    @staticmethod
    def _position_field(position, field_name, default=None):
        if isinstance(position, dict):
            return position.get(field_name, default)
        return getattr(position, field_name, default)

    def _entry(self, position):
        """This position's entry details as the Ledger recorded them (a
        trading.ledger.Holding), or None when the Ledger has no open
        holding for its token (or there is no Ledger)."""
        if self.ledger is None:
            return None
        token_id = str(self._position_field(position, "token_id", "") or "")
        if not token_id:
            return None
        try:
            return self.ledger.holding(token_id)
        except Exception as exc:
            print(f"[PORTFOLIO] Ledger lookup failed for {token_id}: {exc}")
            return None

    def _entry_field(self, position, field_name: str):
        entry = self._entry(position)
        return getattr(entry, field_name, None) if entry is not None else None

    def _resolve_position_fair_value(self, position):
        """The model's fair value (post_prob) recorded at entry."""
        return self._entry_field(position, "post_prob")

    def _resolve_position_asset_type(self, position):
        """This position's asset_type (e.g. "Crypto::BTCUSDT"), needed for
        correlation exposure, since Position itself doesn't carry it."""
        return self._entry_field(position, "asset_type") or None

    def _is_legacy_arbitrage_position(self, position) -> bool:
        """True if the Ledger tags this position with the retired
        "arbitrage" strategy (old databases only)."""
        return self._entry_field(position, "strategy") == "arbitrage"

    def get_book_asset_types(self) -> List[str]:
        """Resolved asset_type for every currently open position — the input
        to correlation exposure/matrix calculations."""
        asset_types = []
        for position in list(getattr(self.bridge, "current_portfolio", []) or []):
            asset_type = self._resolve_position_asset_type(position)
            if asset_type:
                asset_types.append(asset_type)
        return asset_types

    def correlation_exposure_for(self, asset_type: str) -> float:
        """Average correlation between a candidate asset_type and the current book."""
        return self.correlation_tracker.exposure_for_new_position(asset_type, self.get_book_asset_types())

    def _venue_name(self) -> str:
        """The active Venue's name: the venue tag for this module's Ledger rows."""
        return self.executor.venue.name

    def _sell_pending(self) -> bool:
        """A sell order on the active venue is unread and its cash may still
        be on its way. Raising cash waits for it, rather than selling position
        after position. A stuck order (sell_orders.awaiting_cash) is not
        waited for."""
        if self.ledger is None:
            return False
        now = self.clock()
        return any(
            sell_orders.awaiting_cash(order, now)
            for order in self.ledger.sell_orders(venue=self._venue_name())
        )

    def _cash(self) -> float:
        if self.account is not None:
            return self.account.refresh().cash
        return float(self.executor.get_balance())

    def _sell(self, position, reason: str, log_func, price: Optional[float] = None):
        """Sell a whole position at *price* (default: its mark) down to that
        price's floor, if the Gate allows it, record what sold and
        report the attempt back to the Gate. Returns (SaleResult, gave_up):
        gave_up is True on the failure that reaches the exit attempt cap. A
        refused exit is not an attempt. Neither is finding no bid at the floor
        (the market is still there) nor an unread order, which the pipeline
        reports once it knows what sold."""
        if not isinstance(self.gate.can_exit(position), Ok):
            return sell_orders.SaleResult(sell_orders.FAILED), False
        sale = sell_orders.sell(
            self.executor, self.ledger, log_func,
            token_id=str(self._position_field(position, "token_id", "") or ""),
            shares=float(self._position_field(position, "shares", 0.0) or 0.0),
            price=float(
                price if price is not None else self._position_field(position, "current_price", 0.0) or 0.0
            ),
            reason=reason,
            at=self.clock().astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            entry_price=float(self._position_field(position, "initial_price", 0.0) or 0.0),
            side=str(self._position_field(position, "side", "") or "") or None,
        )
        if sale.status in (sell_orders.UNSOLD, sell_orders.PENDING):
            return sale, False
        sold = sale.status != sell_orders.FAILED
        closed = sale.status == sell_orders.SOLD
        return sale, self.gate.record_exit_attempt(position, sold=sold, reason=reason, closed=closed)

    def _exit_position(self, position, level: str, threshold: float, extra: dict, log_func,
                       price: Optional[float] = None) -> bool:
        """Sell a position at *price* (default: its mark) and log the exit.
        Returns True if sold.

        Gives up silently once the Gate's exit attempt cap is reached for
        the token — a position that can't sell isn't going to start
        succeeding on attempt 2,001.
        """
        token_id = str(self._position_field(position, "token_id", "") or "")

        if not isinstance(self.gate.can_exit(position), Ok):
            return False

        shares = float(self._position_field(position, "shares", 0.0) or 0.0)
        current_price = float(
            price if price is not None else self._position_field(position, "current_price", 0.0) or 0.0
        )
        # Entry price — needed (alongside the exit "price" above) so the
        # dashboard's "Avg $/share (Closed)" stat can compute a genuine
        # per-share delta (price - initial_price) rather than needing to
        # reverse-engineer it from pnl_ratio, which isn't logged by every
        # exit reason.
        initial_price = float(self._position_field(position, "initial_price", 0.0) or 0.0)

        sale, gave_up = self._sell(position, level, log_func, price=current_price)
        sold = sale.status in (sell_orders.SOLD, sell_orders.PARTIAL)
        if sold:  # what sold, at what it sold for
            shares, current_price = sale.shares, sale.price

        log_func(level, "Portfolio", token_id, {
            "threshold": threshold,
            "shares": shares,
            "price": current_price,
            "initial_price": initial_price,
            "sold": sold,
            **({"order_unread": True} if sale.status == sell_orders.PENDING else {}),
            **({"no_bid_at_floor": True} if sale.status == sell_orders.UNSOLD else {}),
            **({"gave_up_after_max_attempts": True} if gave_up else {}),
            **extra,
        })

        if gave_up:
            self._record_gave_up(position, log_func)

        return sold

    def _record_gave_up(self, position, log_func) -> None:
        """Every exit path calls this on the failed sell that reaches the
        Gate's attempt cap (it happens once per token).

        Only on a venue that doesn't settle resolutions itself (Live run;
        Venue.settles_resolutions): giving up is the signal for "this position's market
        has no live order book left". Per the MAX_EXIT_ATTEMPTS comment in
        trading/gate.py, that's what a resolved/closed Polymarket market
        looks like from here (it doesn't disappear from the positions API,
        it just stops being sellable). sold stays False: there's no
        confirmed on-chain payout (this bot doesn't automate redemption),
        so it's excluded from get_trade_stats()/get_closed_trade_deltas()'s
        P&L aggregation, just surfaced in the Transactions ledger. Dry run's
        equivalent (PaperVenue.resolve_closed_markets) already logs a
        sold=True EXPIRED row with a real payout, so this would only double
        up on that."""
        if self.executor.venue.settles_resolutions:
            return
        token_id = str(self._position_field(position, "token_id", "") or "")
        shares = float(self._position_field(position, "shares", 0.0) or 0.0)
        initial_price = float(self._position_field(position, "initial_price", 0.0) or 0.0)
        side = str(self._position_field(position, "side", "") or "")
        if self.ledger is not None:
            self.ledger.record_resolution(
                token_id=token_id, shares=shares, payout_price=None, venue=self._venue_name(),
                entry_price=initial_price, side=side or None,
            )
        log_func("EXPIRED", "Portfolio", token_id, {
            "shares": shares,
            "price": float(self._position_field(position, "current_price", 0.0) or 0.0),
            "initial_price": initial_price,
            "side": side,
            "market_name": str(self._position_field(position, "market_id", "") or ""),
            "sold": False,
            "reason": (
                f"Gave up selling after {MAX_EXIT_ATTEMPTS} failed attempts — "
                "market most likely resolved/closed on Polymarket. On-chain "
                "redemption is not automated by this bot."
            ),
        })

    def _hold_valuation(self, position):
        """(hold EV, bid, sell value) of a held position, or None when it
        can't be judged: no fair value recorded at entry, or no bid.

        The sell value is what one share fetches now: the held token's best
        bid minus the taker fee per share. The Ledger keeps no fee schedule
        for a held market, so the assumed one (core/fees.py) is used. The
        hold EV is the held side's fair value (post_prob for YES, 1 -
        post_prob for NO) over that sell value, minus one: the same measure
        as a candidate's EV on the cash a sale would raise."""
        post_prob = self._resolve_position_fair_value(position)
        token_id = str(self._position_field(position, "token_id", "") or "")
        if post_prob is None or not token_id:
            return None
        bid = self.executor.venue.best_bid(token_id)
        if bid is None:
            return None
        sell_value = float(bid) - ASSUMED_FEE_SCHEDULE.per_share(float(bid))
        if sell_value <= 0.0:
            return None
        side = str(self._entry_field(position, "side") or self._position_field(position, "side", "") or "")
        fair = 1.0 - float(post_prob) if side.upper() == "NO" else float(post_prob)
        return fair / sell_value - 1.0, float(bid), sell_value

    def free_up_capital(self, required_amount: float, candidate_ev: float, log_func) -> bool:
        """The Opportunity swap: raise *required_amount* of cash for an entry
        whose EV is *candidate_ev* by selling, at their bid and weakest hold
        EV first, only positions the candidate beats by min_improvement.
        Returns True once the cash is there."""
        self.refresh_positions()

        if self._cash() >= float(required_amount):
            return True
        if self._sell_pending():
            return False

        swappable = []
        for position in list(self.bridge.current_portfolio):
            valuation = self._hold_valuation(position)
            if valuation is None:
                continue
            hold_ev = valuation[0]
            if float(candidate_ev) >= hold_ev + self.min_improvement:
                swappable.append((valuation, position))
        swappable.sort(key=lambda item: item[0][0])

        for (hold_ev, bid, sell_value), position in swappable:
            token_id = str(self._position_field(position, "token_id", "") or "")
            sale, gave_up = self._sell(position, "OPPORTUNITY-SWAP", log_func, price=bid)
            if gave_up:
                self._record_gave_up(position, log_func)
            if sale.status == sell_orders.PENDING:
                break
            if sale.status not in (sell_orders.SOLD, sell_orders.PARTIAL):
                continue

            cash = self._cash()
            log_func("OPPORTUNITY-SWAP", "Portfolio", token_id, {
                "message": f"Sold {token_id} to fund a higher-EV entry.",
                "shares": sale.shares,
                "price": sale.price,
                "bid": bid,
                "sell_value": round(sell_value, 4),
                "hold_ev": round(hold_ev, 4),
                "candidate_ev": round(float(candidate_ev), 4),
                "min_improvement": self.min_improvement,
                "required_amount": round(float(required_amount), 4),
                "current_balance": round(cash, 4),
            })

            if cash >= float(required_amount):
                self.refresh_positions()
                return True

        self.refresh_positions()
        return self._cash() >= float(required_amount)

    def _update_position_analytics(self, position) -> None:
        """Stash each open position's asset_type on the bridge for the
        dashboard's correlation matrix. Not part of any exit decision."""
        if not isinstance(getattr(self.bridge, "position_analytics", None), dict):
            self.bridge.position_analytics = {}
        token_id = str(self._position_field(position, "token_id", "") or "")
        if token_id:
            self.bridge.position_analytics[token_id] = {
                "asset_type": self._resolve_position_asset_type(position),
            }

    def _venues(self) -> dict:
        if self.venues:
            return self.venues
        venue = self.executor.venue
        return {venue.name: venue}

    def _stamp(self) -> str:
        """The injected clock as a Ledger time (UTC)."""
        return self.clock().astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    def _resolve_closed_markets(self, log_func) -> None:
        """Every 15 minutes, settle closed markets on every Venue this wallet
        holds (paper positions keep resolving while trading live), recording
        each settlement in the Ledger under that Venue's name.

        NOT asyncio.to_thread: PaperVenue's pm_trader sqlite3 connection is
        bound to the thread that first used it -- this loop's thread (see
        trading/paper_venue.py). to_thread hands the call to a worker thread,
        which sqlite3 refuses, failing every resolution (28c7637). The
        blocking network calls this makes are accepted the same way other
        blocking calls are in this sequential loop.
        """
        now = time.time()
        if now - self._last_resolve_check_at < 900.0:
            return
        self._last_resolve_check_at = now
        for venue in self._venues().values():
            try:
                venue.resolve_closed_markets(
                    log_func=log_func,
                    on_resolved=lambda resolved, name=venue.name: self._record_resolution(resolved, name),
                )
            except Exception as e:
                log_func("RESOLVE-ERROR", "Engine", venue.name, {"venue": venue.name, "error": str(e)})

    def _settle_unread_sells(self, log_func) -> None:
        """Read every sell order whose fill is unknown (trading/sell_orders.py),
        on every Venue: switching mode must not leave one unfollowed. What sold
        is recorded and logged as the exit it came from; the position is
        managed again from this tick."""
        if self.ledger is None:
            return
        for venue in self._venues().values():
            for order in self.ledger.sell_orders(venue=venue.name):
                try:
                    sold = sell_orders.settle(venue, self.ledger, order, at=self._stamp())
                except Exception as exc:
                    log_func("SYNC-WARN", "Pipeline", order.token_id, {
                        "reason": "unread_sell_settle_failed", "order_id": order.order_id, "error": str(exc),
                    })
                    continue
                if sold is None:
                    continue
                log_func(order.reason, "Portfolio", order.token_id, {
                    "venue": venue.name, "order_id": order.order_id, "ordered_shares": order.shares,
                    "shares": sold, "price": order.price, "initial_price": order.entry_price,
                    "sold": sold > 0,
                })
                # Nothing sold isn't a failed attempt: the venue took the order,
                # so the market is still there.
                if sold > 0:
                    self.gate.record_exit_attempt({"token_id": order.token_id}, sold=True, reason=order.reason,
                                                  closed=sold >= order.shares)

    def _record_resolution(self, resolved: dict, venue: str) -> None:
        """Record one market resolution reported by *venue* (see
        Venue.resolve_closed_markets(on_resolved=...)) in the Ledger."""
        if self.ledger is None:
            return
        self.ledger.record_resolution(
            token_id=resolved["token_id"],
            shares=float(resolved["shares"]),
            payout_price=float(resolved["payout_price"]),
            venue=venue,
            entry_price=resolved.get("entry_price"),
            side=resolved.get("side"),
            market_name=resolved.get("market_name"),
            at=self._stamp(),
        )

    def manage_portfolio(self, log_func):
        self._resolve_closed_markets(log_func)
        self._settle_unread_sells(log_func)
        self.refresh_positions()

        for position in list(self.bridge.current_portfolio):
            # A retired-strategy leg from an old database gets no handling,
            # not even an exit. Crypto positions are unaffected.
            if self._is_legacy_arbitrage_position(position):
                continue

            self._update_position_analytics(position)

            # Exits are judged on the held token's best bid, the price it
            # could be sold at now. No bid: no exit check this tick.
            token_id = str(self._position_field(position, "token_id", "") or "")
            entry_price = float(self._position_field(position, "initial_price", 0.0) or 0.0)
            bid = self.executor.venue.best_bid(token_id) if token_id else None
            if bid is None or entry_price <= 0.0:
                continue
            pnl_ratio = (float(bid) - entry_price) / entry_price

            if pnl_ratio >= self.take_profit_pct:
                self._exit_position(position, "TAKE-PROFIT", self.take_profit_pct,
                                    {"pnl_ratio": pnl_ratio, "bid": bid}, log_func, price=bid)
            elif pnl_ratio <= self.stop_loss_pct:
                self._exit_position(position, "STOP-LOSS", self.stop_loss_pct,
                                    {"pnl_ratio": pnl_ratio, "bid": bid}, log_func, price=bid)

        self.refresh_positions()
