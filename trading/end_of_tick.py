"""The end-of-tick step: settle resting entries, reconcile the Venue with the
Ledger, then publish status for the dashboard.

Reconcile may change the Ledger (resting-entry settlement), so it runs before
the status is published. The pipeline calls it every tick, before any early
return, including while drawdown-paused.
"""

from typing import Callable

from trading.venue import SHARE_TOLERANCE, PositionsUnavailable
from store import writer as store_writer


class EndOfTick:
    def __init__(self, *, executor, ledger, bridge, db_path, active_venue: Callable, clock: Callable, log_func):
        self.executor = executor
        self.ledger = ledger
        self.bridge = bridge
        self.db_path = db_path
        self._active_venue = active_venue
        self.clock = clock
        self.log_func = log_func
        self._last_drift = None  # last logged Venue/Ledger drift (see _reconcile())
        self._positions_unavailable = False  # outage logged (see _reconcile())

    def run(self, account) -> None:
        """Settle, reconcile, publish. *account* is this tick's Account
        snapshot. Resting-entry settlement runs inside the reconcile, once
        the Venue's holdings are read: an outage skips both, as before."""
        self._reconcile()
        self._publish_status(account)

    def _publish_status(self, account) -> None:
        """Flush this tick's live state to the DB for the dashboard process
        (ui/store_writer.py's engine_status/open_positions tables)."""
        store_writer.write_engine_status(
            db_path=self.db_path,
            balance=account.cash,
            starting_balance=float(self.bridge.starting_balance),
            position_value=account.open_position_value,
            unrealized_pnl=account.unrealized_pnl,
            watch_only=account.watch_only,
            venue=self._active_venue().name,
        )
        store_writer.write_open_positions(
            db_path=self.db_path,
            positions=list(getattr(self.bridge, "current_portfolio", None) or []),
            position_analytics=dict(getattr(self.bridge, "position_analytics", None) or {}),
        )

    def _reconcile(self) -> None:
        """Compare the active Venue's holdings (authoritative for share
        quantities) with the Ledger's open positions on that venue, and log
        drift: tokens only one side holds, and share-count mismatches.

        Detection only; nothing is corrected. A drift is logged
        (RECONCILE-DRIFT) when it first appears or changes, and its
        clearing is logged (RECONCILE-OK), so an unchanged drift doesn't
        flood the event log every tick.

        While the Venue can't read its positions (PositionsUnavailable)
        the tick's reconcile is skipped, unfilled entries included: an
        outage is not absence. It is logged once per outage
        (RECONCILE-UNAVAILABLE).
        """
        venue = self._active_venue()
        if self.ledger is None or venue is None:
            return
        try:
            venue_shares: dict = {}
            for p in venue.open_positions():
                token = str(getattr(p, "token_id", "") or "")
                venue_shares[token] = venue_shares.get(token, 0.0) + float(getattr(p, "shares", 0.0) or 0.0)
            ledger_shares = {h.token_id: float(h.shares) for h in self.ledger.open_positions(venue=venue.name)}
        except PositionsUnavailable as exc:
            if not self._positions_unavailable:
                self.log_func("RECONCILE-UNAVAILABLE", "Pipeline", venue.name, {
                    "venue": venue.name, "reason": "positions_unavailable", "error": str(exc),
                })
            self._positions_unavailable = True
            return
        except Exception as exc:
            self.log_func("SYNC-WARN", "Pipeline", "reconcile", {"reason": "reconcile_failed", "error": str(exc)})
            return
        self._positions_unavailable = False

        # An unread sell order accounts for the difference until it is read.
        selling = {o.token_id for o in self.ledger.sell_orders(venue=venue.name)}

        if self.executor.settle_resting_entries(self.log_func, self.clock()):
            ledger_shares = {h.token_id: float(h.shares) for h in self.ledger.open_positions(venue=venue.name)}

        venue_only = {t: n for t, n in venue_shares.items() if t not in ledger_shares and n > 0}
        ledger_only = {t: n for t, n in ledger_shares.items() if t not in venue_shares}
        mismatch = {
            t: {"venue": venue_shares[t], "ledger": n}
            for t, n in ledger_shares.items()
            if t in venue_shares and abs(venue_shares[t] - n) > SHARE_TOLERANCE
        }
        drift = {
            kind: {t: v for t, v in found.items() if t not in selling}
            for kind, found in (
                ("venue_only", venue_only), ("ledger_only", ledger_only), ("share_mismatch", mismatch),
            )
        }
        signature = (venue.name, repr(sorted((k, repr(sorted(v.items()))) for k, v in drift.items())))
        previous = self._last_drift
        if any(drift.values()):
            if signature != previous:
                self.log_func("RECONCILE-DRIFT", "Pipeline", venue.name, {"venue": venue.name, **drift})
            self._last_drift = signature
        elif previous is not None:
            self.log_func("RECONCILE-OK", "Pipeline", venue.name, {"venue": venue.name})
            self._last_drift = None
