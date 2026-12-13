"""The Gate: the single owner of "may I enter / exit this market?".

`can_enter(market)` answers Ok or Skip(reason) from two facts:

- holdings in the Ledger (so the answer survives restarts), on either side
  of the market, matched by YES/NO token and by (condition_id, side);
- the post-exit cooldown, derived from the Ledger's recorded full exits
  (so it survives restarts too).

`can_exit(position)` answers Ok or Skip(reason) for every exit path
(take-profit, stop-loss, Opportunity swap): a token with a sell order whose
fill is still unread (Ledger) isn't sold again until it is read. Each path
reports its sell attempt with `record_exit_attempt`, which counts failures
toward the attempt cap (stored in the Ledger, so the cap survives restarts)
and starts the post-exit cooldown once a sale closes the whole position.

Ok is truthy and Skip is falsy; callers check with `isinstance`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional

from trading.venue import MarketRef, normalize_side


@dataclass(frozen=True)
class Ok:
    """Entry allowed."""

    def __bool__(self) -> bool:
        return True


@dataclass(frozen=True)
class Skip:
    reason: str
    detail: dict = field(default_factory=dict)

    def __bool__(self) -> bool:
        return False


ALREADY_OWNED = "already_owned_in_portfolio"
EXIT_COOLDOWN = "exit_cooldown"
EXIT_ATTEMPTS_EXHAUSTED = "exit_attempts_exhausted"
SELL_ORDER_UNREAD = "sell_order_unread"

# A position whose market has disappeared (resolved/closed while still held)
# can never sell. Without a cap it was retried every tick: one incident
# retried a single dead position ~2,000 times over 15+ hours. After this many
# consecutive failed sells of one token, by any exit path, stop trying.
MAX_EXIT_ATTEMPTS = 5

# After a sale, by any exit, block re-entry on that token for this long.
# Without it the bot bought, exited and re-bought the same market (one token
# was bought 5x and sold 3x for -$9.50). Take-profit is no exception: selling
# at the bid and buying back at the ask on the next tick, with no new
# information, only pays the spread.
EXIT_COOLDOWN_HOURS = 24


def _token_of(position) -> str:
    if isinstance(position, dict):
        return str(position.get("token_id", "") or "")
    return str(getattr(position, "token_id", "") or "")


class Gate:
    def __init__(
        self,
        ledger,
        venue_name_fn: Optional[Callable[[], str]] = None,
        clock: Optional[Callable[[], datetime]] = None,
    ):
        """`ledger` may be None (nothing is held). `venue_name_fn()` names
        the active venue ("paper" | "live"); when given, holdings recorded
        on the other venue don't count. `clock()` is the cooldown's "now";
        default: UTC now (the documented exception to the pipeline clock)."""
        self._ledger = ledger
        self._venue_name_fn = venue_name_fn
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._exit_attempts: dict = {}  # token_id -> consecutive failed sells
        self._exit_cooldowns: dict = {}  # token_id -> earliest re-entry time (UTC)

    # ------------------------------------------------------------------

    def can_enter(self, market: Any) -> Ok | Skip:
        ref = MarketRef.from_market(market)
        holdings = self._Holdings(self._open_holdings())
        if holdings.on_market(ref) is not None:
            return Skip(ALREADY_OWNED)
        cooling = self._cooldown(ref)
        return cooling if cooling is not None else Ok()

    def _cooldown(self, ref: MarketRef) -> Optional[Skip]:
        """Skip if either of the market's tokens is inside its post-exit
        cooldown (a NO-side exit is recorded under the NO token)."""
        for token in (ref.yes_token_id, ref.no_token_id):
            until = self.exit_cooldown_until(token) if token else None
            if until is not None:
                return Skip(EXIT_COOLDOWN, {"until": str(until)})
        return None

    # ------------------------------------------------------------------

    def can_exit(self, position) -> Ok | Skip:
        """May this position be sold now? Every exit path asks before
        selling, and reports the outcome with `record_exit_attempt`."""
        token = _token_of(position)
        attempts = self._attempts(token)
        if token and attempts >= MAX_EXIT_ATTEMPTS:
            return Skip(EXIT_ATTEMPTS_EXHAUSTED, {"attempts": attempts})
        if token and self._ledger is not None:
            venue = self._venue_name_fn() if self._venue_name_fn is not None else None
            if self._ledger.sell_orders(venue=venue, token_id=token):
                return Skip(SELL_ORDER_UNREAD)
        return Ok()

    def record_exit_attempt(self, position, sold: bool, reason: str, closed: bool = True) -> bool:
        """Report one sell attempt. *closed* says whether a sale closed the
        whole position; the post-exit cooldown starts only then (after a
        partial sale the rest is still held). Returns True when this failure
        is the one that reaches the attempt cap (it happens once per token)."""
        token = _token_of(position)
        if not token:
            return False
        if sold:
            self._set_attempts(token, 0)
            if closed:
                self._exit_cooldowns[token] = self._clock() + timedelta(hours=EXIT_COOLDOWN_HOURS)
            return False
        attempts = self._attempts(token) + 1
        self._set_attempts(token, attempts)
        return attempts == MAX_EXIT_ATTEMPTS

    def exit_cooldown_until(self, token_id: str) -> Optional[datetime]:
        """When the token's post-exit cooldown ends, or None if it has none:
        24h after the later of this run's full exit and the Ledger's last
        recorded full exit. Expired entries are pruned on access."""
        now = self._clock()
        for tok in [t for t, until in self._exit_cooldowns.items() if now >= until]:
            del self._exit_cooldowns[tok]
        until = self._exit_cooldowns.get(str(token_id))
        if self._ledger is not None:
            exited = self._ledger.last_full_exit(str(token_id), venue=self._venue())
            if exited is not None:
                recorded = exited + timedelta(hours=EXIT_COOLDOWN_HOURS)
                if recorded > now and (until is None or recorded > until):
                    until = recorded
        return until

    def _venue(self) -> Optional[str]:
        return self._venue_name_fn() if self._venue_name_fn is not None else None

    def _attempts(self, token: str) -> int:
        if self._ledger is not None:
            return self._ledger.exit_attempts(token, venue=self._venue() or "")
        return self._exit_attempts.get(token, 0)

    def _set_attempts(self, token: str, attempts: int) -> None:
        if self._ledger is not None:
            self._ledger.set_exit_attempts(token, attempts, venue=self._venue() or "")
        elif attempts:
            self._exit_attempts[token] = attempts
        else:
            self._exit_attempts.pop(token, None)

    # ------------------------------------------------------------------

    def _open_holdings(self) -> list:
        if self._ledger is None:
            return []
        venue = self._venue_name_fn() if self._venue_name_fn is not None else None
        return self._ledger.open_positions(venue=venue)

    class _Holdings:
        """Open Ledger holdings indexed by token and by (condition_id, side).
        Backfilled holdings have no condition_id, so token matching is what
        finds them."""

        def __init__(self, holdings: list):
            self.by_token = {h.token_id: h for h in holdings}
            self.by_condition = {
                (h.condition_id, normalize_side(h.side)): h for h in holdings if h.condition_id
            }

        def on_side(self, ref: MarketRef, side: str):
            token = ref.token_for(side)
            if side == "NO" and not ref.no_token_id:
                token = None  # no NO token known: only condition_id can match
            held = self.by_token.get(token) if token else None
            if held is None and ref.condition_id:
                held = self.by_condition.get((ref.condition_id, side))
            return held

        def on_market(self, ref: MarketRef):
            return self.on_side(ref, "YES") or self.on_side(ref, "NO")
