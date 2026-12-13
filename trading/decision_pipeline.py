"""Central sequential trading pipeline.

Pipeline order per loop:
1. Hunt   — find every active market via PolymarketScannerHunter
2. Evaluate — compute fair value, EV, side (YES/NO) for each; keep those
   clearing MIN_EV, best EV first
3. Risk & Budget — the Stake, Opportunity swap, cash guards
4. Execute — submit order via TradeExecutor
Steps 3-4 repeat per candidate until the budget, trade count or cash runs out.
"""

import asyncio
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from brains import get_brain_for_asset_type
from brains.base import calculate_tte
from core.fees import fee_schedule_or_assumed
from core.models import PRICE_FLOOR, PRICE_CEILING, MarketData
from core.wallet_context import WalletContext
from trading.account import Account, Refused
from trading.end_of_tick import EndOfTick
from trading.gate import Skip
from trading.venue import (
    most_fee_on_buy,
)
from store import reader as store_reader


@dataclass
class CandidateTrade:
    market: MarketData
    token_id: str
    asset_type: str
    question: str
    post_prob: float
    pre_prob: float
    model_used: str
    price_yes: float                   # Executable price of YES (best ask)
    price_no: float                    # Executable price of NO (1 - best bid)
    side: str
    ev_yes: float
    ev_no: float
    final_ev: float
    entry_price: float
    entry_k: Optional[float] = None    # the market-anchor trust dial applied (see TradeSignal)
    edge: Optional[float] = None       # the chosen side's fair value - its Executable price
    strategy_type: str = "model"       # "model" for brain-driven trades
    correlation_exposure: float = 0.0  # avg correlation with the currently open book (see trading/correlation.py)
    # Entry-snapshot inputs, logged so forward calibration (see
    # scripts/forward_calibration.py) can bucket resolved trades by moneyness
    # and horizon the way the historical backtest did - these cannot be
    # reconstructed after the fact, so capture them at entry time.
    spot: float = 0.0                  # underlying spot price at evaluation
    tte_days: float = 0.0              # time-to-expiry in days at evaluation


# Below this much cash (or approved bet) no entry is placed.
SAFE_MINIMUM_USD = 1.0

# Per-market skip rows: written once per (status, reason), not every tick.
DEDUPED_LEVELS = frozenset({"FILTERED", "SCAN-SKIP", "REJECTED"})


class _DedupedLog:
    """Wraps the engine's log_func so a market's skip rows (DEDUPED_LEVELS)
    reach hunt_history only the first time, or when the (status, reason)
    changes. With a ~2 s loop every skipped market used to write a row per
    tick. Any other row for a market (TRACK, an exit) forgets it, and so
    does a tick in which the market logs nothing (it dropped out), so the
    next skip is written again. Every other row is always written."""

    def __init__(self, log_func):
        self._log_func = log_func
        self._last: dict = {}   # token_id -> (level, reason) last written
        self._seen: set = set()  # token_ids that logged this tick

    def __call__(self, level, asset_type, token_id, payload):
        key = str(token_id or "")
        self._seen.add(key)
        if level in DEDUPED_LEVELS and key:
            reason = payload.get("reason") if isinstance(payload, dict) else None
            if self._last.get(key) == (level, reason):
                return
            self._last[key] = (level, reason)
        else:
            self._last.pop(key, None)
        self._log_func(level, asset_type, token_id, payload)

    def end_tick(self) -> None:
        """Forget markets that logged nothing this tick."""
        for key in [k for k in self._last if k not in self._seen]:
            del self._last[key]
        self._seen.clear()


class SequentialTradingPipeline:
    def __init__(self, ctx: WalletContext, log_func, delay: float | None = None, clock=None):
        if not all([ctx.executor, ctx.scanner, ctx.portfolio_manager]):
            missing = [name for name, val in [
                ("executor", ctx.executor),
                ("scanner", ctx.scanner),
                ("portfolio_manager", ctx.portfolio_manager),
            ] if val is None]
            raise ValueError(f"WalletContext missing required components: {missing}")

        self.ctx = ctx
        self.bridge = ctx.bridge
        self.config = ctx.config
        self.db_path = ctx.db_path
        self.log_func = log_func = _DedupedLog(log_func)
        self.loop_delay = float(delay) if delay is not None else float(self.config.loop_delay_seconds)
        # UTC "now" for the Account's daily budget reset.
        self.clock = clock or (lambda: datetime.now(timezone.utc))

        # Entry pricing (the market-anchored blend) lives in
        # BaseBrain.evaluate() (brains/base.py), which this pipeline calls
        # directly rather than re-deriving fair value itself.

        self.executor = ctx.executor
        self.hunter = ctx.scanner

        # The pipeline owns the active Venue: every Venue this wallet can
        # trade on, by name, and the one traded on now. A mode change from
        # the dashboard swaps it at a tick boundary (see
        # _apply_mode_request()), so no tick runs half Dry run, half Live
        # run. self.venue is the only reference: the executor, the Account
        # and (through the executor) the Gate and PortfolioManager all read
        # it, and its `name` is the venue tag on every Ledger row.
        self.venue = self.executor.venue
        self.executor.trade_on(lambda: self.venue)
        self.venues = dict(getattr(ctx, "venues", None) or {})
        self.venues.setdefault(self.venue.name, self.venue)
        self._refused_mode: str | None = None
        # Typed trade record (trading/ledger.py). The engine is its only
        # writer; None (e.g. a bare test context) means not recording.
        self.ledger = getattr(ctx, "ledger", None)

        self.portfolio_manager = ctx.portfolio_manager

        # Entry and exit eligibility (already held on either side, post-exit
        # cooldown, exit attempt cap) for model entries
        # and every exit path. One Gate, shared with the PortfolioManager
        # that makes the exits, so an exit's cooldown blocks re-entry here.
        # Holdings come from the Ledger, so the answer survives restarts.
        self.gate = self.portfolio_manager.gate

        # The single writer of cash, equity, the drawdown breaker and the
        # daily budget (spend limits, trade counts, max-bet ceiling) for
        # model entries. It reads whichever Venue the
        # pipeline has active, so a mode swap at the tick boundary moves
        # cash with it. Exits that need fresh cash (free_up_capital) read it
        # through the same Account.
        self.account = Account(
            active_venue=lambda: self.venue,
            bridge=self.bridge,
            ledger=self.ledger,
            max_drawdown_pct=float(getattr(self.config, "max_drawdown_pct", 0.20)),
            log_func=log_func,
            config=self.config,
        )
        self.account.daily_reset(self.clock())
        ctx.account = self.account
        self.portfolio_manager.account = self.account

        self.end_of_tick = EndOfTick(
            ledger=self.ledger, bridge=self.bridge, db_path=self.db_path,
            active_venue=lambda: self.venue, log_func=log_func,
        )

        self._sync_account()
        if float(getattr(self.bridge, "starting_balance", 0.0) or 0.0) <= 0.0:
            self.bridge.starting_balance = self.account.cash

    def _sync_account(self):
        """Refresh the positions list risk works from, then the Account
        (cash, equity, drawdown breaker) from the active Venue."""
        try:
            self.portfolio_manager.refresh_positions()
        except Exception as exc:
            self.log_func("SYNC-WARN", "Pipeline", "portfolio", {"reason": "positions_fetch_failed", "error": str(exc)})
        self.account.refresh()

    def _reject(self, level: str, candidate: CandidateTrade, payload: dict):
        """Log a rejection and signal the pipeline to skip the candidate."""
        self.log_func(level, candidate.asset_type, candidate.token_id, payload)
        return 0.0, None

    @staticmethod
    def _analytics_log_fields(candidate: CandidateTrade) -> dict:
        """Pricing/risk fields for log payloads (pricing, strategy and
        correlation fields) — lets us compare the raw brain against the
        market-anchored edge, from the trade history alone."""
        return {
            "pre_prob": round(candidate.pre_prob, 4),
            "post_prob": round(candidate.post_prob, 4),
            "entry_k": round(candidate.entry_k, 4) if candidate.entry_k is not None else None,
            "edge": round(candidate.edge, 4) if candidate.edge is not None else None,
            "strategy_type": candidate.strategy_type,
            "correlation_exposure": round(candidate.correlation_exposure, 4),
        }

    async def _stage_hunt(self) -> list:
        """Run market discovery off the event loop: every (market, hunter)
        found this tick.

        get_active_markets() does synchronous HTTP round-trips (Gamma pages,
        spot/vol per asset; see CryptoHunter.hunt) — calling it directly
        would block this coroutine's single-threaded event loop for the
        whole scan. asyncio.to_thread runs it on a worker thread instead,
        so the loop stays free.
        """
        t0 = time.monotonic()
        found = await asyncio.to_thread(self.hunter.get_active_markets, self.log_func)
        elapsed = time.monotonic() - t0
        self.log_func("HUNT-TIMING", "Pipeline", "", {"elapsed_s": round(elapsed, 1), "markets": len(found)})

        if not found:
            self.bridge.status = "No markets found. Waiting..."
        return found

    def _stage_rank(self, candidates: list) -> list:
        """The candidates that clear MIN_EV (the one entry threshold), best
        EV first. Those that fail it are logged and dropped."""
        ranked = []
        for candidate in candidates:
            if candidate.final_ev < float(self.config.min_ev):
                self._reject("REJECTED", candidate, {
                    "market_name": candidate.question,
                    "reason": "EV below dynamic threshold",
                    "ev_yes": round(candidate.ev_yes, 4),
                    "ev_no": round(candidate.ev_no, 4),
                    "side": candidate.side,
                    "ev": round(candidate.final_ev, 4),
                    "threshold": float(self.config.min_ev),
                    **self._analytics_log_fields(candidate),
                })
                continue
            ranked.append(candidate)
        return sorted(ranked, key=lambda c: c.final_ev, reverse=True)

    def _entries_exhausted(self) -> bool:
        """No further entry can go through this tick: cash is gone, or the
        Account refuses the next Stake (budget spent, trade count reached)."""
        return self.account.cash < SAFE_MINIMUM_USD or isinstance(self.account.reserve(), Refused)

    def _stage_evaluate_ev(self, market, hunter) -> CandidateTrade | None:
        token_id = str(getattr(market, "market_id", "") or "")
        asset_type = str(getattr(market, "asset_type", "") or "")
        question = str(getattr(market, "market_name", "") or getattr(market, "question", ""))

        # Already held (YES or NO side, per the Ledger) or inside the
        # post-exit cooldown: see trading/gate.py.
        decision = self.gate.can_enter(market)
        if isinstance(decision, Skip):
            self.log_func("SCAN-SKIP", asset_type, token_id, {"reason": decision.reason, **decision.detail})
            return None

        self.bridge.status = f"Scanning {asset_type}: {question[:60]}..."
        self.bridge.market_question = question
        self.bridge.market_asset_type = asset_type
        self.bridge.current_token_id = token_id

        # The price bounds apply to the chosen side's Executable price, in
        # _stage_risk_and_budget(); the hunter passed on only markets with
        # both quotes and at least one side inside them.
        self.bridge.market_poly = float(getattr(market, "initial_price", 0.0) or 0.0)

        live_truth = hunter.get_live_truth(market)
        if live_truth is None:
            self.log_func("SCAN-SKIP", asset_type, token_id, {"reason": "live_truth unavailable"})
            return None

        # live_truth is a bare float for most hunters, but CryptoHunter now
        # returns CCXTDataClient's enriched data package (dict) — keep the
        # bridge display field numeric either way.
        self.bridge.market_actual = (
            float(live_truth.get("spot_price") or 0.0) if isinstance(live_truth, dict) else float(live_truth)
        )
        brain = get_brain_for_asset_type(asset_type)

        # Pricing (market-anchored interpolation between market and brain) is
        # computed inside evaluate() — see brains/base.py.
        signal = brain.evaluate(
            market, live_truth, min_ev=float(self.config.min_ev),
            entry_k=self.config.entry_k,
        )

        # Read AFTER evaluate() — get_brain_for_asset_type() constructs a
        # fresh brain every call, so last_model_used only reflects this
        # scan's actual choice (short_term/standard_bs/first_passage/...)
        # once evaluate() -> _calculate_probability() has set it. Reading it
        # any earlier just captures __init__'s default, permanently.
        model_used = getattr(brain, "last_model_used", "unknown")

        pre_prob = signal.pre_prob
        post_prob = signal.post_prob

        entry_k = signal.entry_k
        edge = signal.edge

        self.bridge.forecast = float(post_prob)

        price_yes = market.executable_price("YES")
        price_no = market.executable_price("NO")
        fair_no = 1.0 - float(post_prob)
        ev_yes = signal.ev_yes
        ev_no = signal.ev_no
        self.bridge.ev = float(ev_yes)

        side = signal.side
        final_ev = signal.expected_value
        entry_price = float(signal.entry_price)

        # Correlation exposure (see trading/correlation.py): how correlated
        # this candidate is with the currently open book, on average — logged
        # for analysis, not yet a hard sizing input (that's future work).
        correlation_exposure = self.portfolio_manager.correlation_exposure_for(asset_type)

        diag = (
            f"[EV-MATH] raw_p={pre_prob:.3f} "
            f"YES(P: {price_yes:.3f}, FV: {float(post_prob):.3f}, EV: {ev_yes:.2f}) | "
            f"NO(P: {price_no:.3f}, FV: {fair_no:.3f}, EV: {ev_no:.2f}) | PICK: {side}"
            f" | entry_k={entry_k:.3f} edge={edge:.3f}"
        )
        print(diag)
        self.bridge.terminal_logs.appendleft(diag)

        return CandidateTrade(
            market=market,
            token_id=token_id,
            asset_type=asset_type,
            question=question,
            post_prob=float(post_prob),
            pre_prob=pre_prob,
            model_used=model_used,
            price_yes=price_yes,
            price_no=price_no,
            side=side,
            ev_yes=float(ev_yes),
            ev_no=float(ev_no),
            final_ev=float(final_ev),
            entry_price=float(entry_price),
            entry_k=entry_k,
            edge=edge,
            strategy_type="model",
            correlation_exposure=float(correlation_exposure),
            spot=(
                float(live_truth.get("spot_price") or 0.0)
                if isinstance(live_truth, dict) else float(live_truth)
            ),
            tte_days=float(calculate_tte(getattr(market, "expiry_date", None))),
        )

    def _stage_risk_and_budget(self, candidate: CandidateTrade):
        cash_balance = self.account.cash

        if cash_balance < SAFE_MINIMUM_USD:
            self.bridge.status = "Portfolio Management Mode (cash below $1.00)"
            self.log_func("PORTFOLIO-MODE", "Pipeline", "cash_guard", {
                "reason": "insufficient_cash_for_new_entries",
                "cash": round(cash_balance, 4),
                "open_positions_value": round(self.account.snapshot().open_position_value, 4),
                "minimum_required_cash": round(SAFE_MINIMUM_USD, 4),
            })
            return 0.0, None

        if candidate.entry_price < PRICE_FLOOR or candidate.entry_price > PRICE_CEILING:
            return self._reject("FILTERED", candidate, {
                "market_name": candidate.question,
                "reason": "entry price out of bounds for selected side",
                "side": candidate.side,
                "entry_price": round(candidate.entry_price, 4),
                "price_floor": PRICE_FLOOR,
                "price_ceiling": PRICE_CEILING,
                "price_yes": round(candidate.price_yes, 4),
                "price_no": round(candidate.price_no, 4),
            })

        # Every entry spends the Stake; the Account caps it at what is left
        # of today's budget, or refuses it (budget spent, daily trade count
        # reached).
        budget = self.account.reserve()
        if isinstance(budget, Refused):
            return self._reject("REJECTED", candidate, {
                "market_name": candidate.question,
                "reason": budget.reason,
                **budget.detail,
            })
        desired_bet = budget.usd

        # Cash has to cover the bet and its fee.
        schedule = fee_schedule_or_assumed(candidate.market.fee_schedule, candidate.token_id)
        cash_needed = desired_bet + most_fee_on_buy(schedule, desired_bet)
        available_cash = cash_balance
        freed_cash = 0.0
        if available_cash < cash_needed:
            # Opportunity swap: sell only positions this candidate beats by
            # min_improvement (judged on their sell value).
            try:
                self.portfolio_manager.free_up_capital(cash_needed, candidate.final_ev, self.log_func)
            except Exception as exc:
                print(f"[PIPELINE] free_up_capital failed: {exc}")

            # What the sales actually freed, as the Venue reports it.
            available_cash = self.account.refresh().cash
            freed_cash = max(0.0, available_cash - cash_balance)

        approved_bet = desired_bet
        if available_cash < cash_needed:
            # The most the cash covers with its fee, in whole cents.
            affordable = available_cash / (1.0 + most_fee_on_buy(schedule, 1.0))
            approved_bet = min(desired_bet, math.floor(affordable * 100.0) / 100.0)
        if approved_bet < SAFE_MINIMUM_USD:
            return self._reject("REJECTED", candidate, {
                "market_name": candidate.question,
                "reason": "insufficient_cash",
                "approved_bet": round(approved_bet, 4),
                "available_cash": round(available_cash, 4),
                "freed_cash": round(freed_cash, 4),
                "desired_bet": round(desired_bet, 4),
            })

        if approved_bet < desired_bet:
            self.log_func("BET-DOWNSIZE", candidate.asset_type, candidate.token_id, {
                "market_name": candidate.question,
                "reason": "using available cash instead of the Stake",
                "desired_bet": round(desired_bet, 4),
                "actual_bet": round(approved_bet, 4),
                "available_cash": round(available_cash, 4),
            })

        return approved_bet, {
            "available_cash": available_cash,
            "desired_bet": desired_bet,
        }

    def _record_model_entry(self, candidate: CandidateTrade, entry) -> None:
        """Record one model entry in the Ledger, with its entry details.
        Token, side, price and shares are what filled
        (TradeExecutor.evaluate_and_execute()'s PlacedEntry)."""
        if self.ledger is None:
            return
        self.ledger.record_entry(
            token_id=entry.token_id,
            condition_id=getattr(candidate.market, "condition_id", None),
            side=entry.side,
            shares=entry.shares,
            price=entry.price,
            venue=self.venue.name,
            strategy="crypto",
            asset_type=candidate.asset_type,
            market_name=candidate.question,
            pre_prob=float(candidate.pre_prob),
            post_prob=float(candidate.post_prob),
            edge=candidate.edge,
            entry_k=candidate.entry_k,
            at=self._stamp(),
        )

    def _apply_mode_request(self) -> None:
        """Tick boundary: trade on the Venue the dashboard asked for.

        Polled from engine_control (DB) rather than read off self.bridge:
        the dashboard runs as a separate OS process (see run_engine.py).
        Defaults to paper when no control row exists yet (see
        store_reader.read_live_trading_requested()). A mode with no Venue
        (live without a usable CLOB client) is refused, logged once per
        request.
        """
        wanted = "live" if store_reader.read_live_trading_requested(self.db_path) else "paper"
        current = self.venue.name
        if wanted == current:
            self._refused_mode = None
            return
        venue = self.venues.get(wanted)
        if venue is None:
            if self._refused_mode != wanted:
                self._refused_mode = wanted
                self.log_func("MODE-SWITCH-REFUSED", "Engine", wanted, {
                    "requested": wanted, "active": current, "reason": f"no_{wanted}_venue",
                })
            return
        self._refused_mode = None
        self.venue = venue
        self.log_func("MODE-SWITCH", "Engine", wanted, {"from": current, "to": wanted})

    def _stamp(self) -> str:
        """The pipeline's clock as a Ledger time, so recorded entries fall
        on the same budget day the Account reads them back for."""
        return self.clock().astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    def _stage_execute(self, candidate: CandidateTrade, approved_bet: float, risk_context: dict):
        entry = self.executor.evaluate_and_execute(
            market=candidate.market,
            fair_value=float(candidate.post_prob),
            ev=float(candidate.final_ev),
            entry_price=float(candidate.entry_price),
            bet_amount_usd=float(approved_bet),
            side=candidate.side,
            log_func=self.log_func,
        )
        executed = entry is not None

        if executed:
            self._record_model_entry(candidate, entry)
            self.account.record_fill(entry.cost)  # only what filled is spent
            account = self.account.refresh()
            total_equity = account.equity

            self.log_func("TRACK", candidate.asset_type, candidate.token_id, {
                "market_name": candidate.question,
                "model_used": candidate.model_used,
                "post_prob": round(float(candidate.post_prob), 4),
                "ev": round(float(candidate.final_ev), 4),
                "ev_yes": round(float(candidate.ev_yes), 4),
                "ev_no": round(float(candidate.ev_no), 4),
                "side": candidate.side,
                "bet_usd": round(float(approved_bet), 2),
                **self._analytics_log_fields(candidate),
                "executed": bool(executed),
                "total_equity": round(float(total_equity), 4),
                "max_bet_size_usd": round(float(self.config.max_bet_size_usd), 2),
                "target_bet_usd": round(float(approved_bet), 2),
                "available_cash": round(float(risk_context.get("available_cash", 0.0)), 2),
                "spent_today": round(float(account.spent_today), 2),
                "strike_price": float(getattr(candidate.market, "strike_price", 0.0) or 0.0),
                "expiry_date": str(getattr(candidate.market, "expiry_date", "") or ""),
                # Entry-snapshot fields for forward calibration (joined to the
                # EXPIRED resolution row by token_id — see
                # scripts/forward_calibration.py). market_price_yes is the
                # market's implied YES probability at entry (the "market_prob"
                # the brain's divergence is measured against); pre_prob (in the
                # analytics fields) is the brain's raw probability; spot/tte_days
                # let the analysis bucket by moneyness and horizon. None of
                # these can be reconstructed after the fact.
                "market_price_yes": round(float(candidate.market.implied_prob()), 4),
                "spot": round(float(getattr(candidate, "spot", 0.0)), 2),
                "tte_days": round(float(getattr(candidate, "tte_days", 0.0)), 4),
            })

    async def run_forever(self):
        while True:
            await asyncio.sleep(self.loop_delay)
            await self.tick()

    async def tick(self):
        """One engine loop iteration: mode switch, sync, resolution and exits
        (PortfolioManager), the end-of-tick step (settle, reconcile, publish
        status), then new entries (unless paused): every market found is
        evaluated, and those clearing MIN_EV are entered best-EV-first until
        the Account refuses (budget, trade count) or cash runs out."""
        try:
            await self._tick()
        finally:
            self.log_func.end_tick()

    async def _tick(self):
        self.account.daily_reset(self.clock())

        self._apply_mode_request()

        self._sync_account()
        self.portfolio_manager.manage_portfolio(self.log_func)  # exits always run, even while paused
        self._sync_account()
        account = self.account.snapshot()

        self.end_of_tick.run(account)  # every tick, before any early return

        if account.drawdown_paused:
            return  # circuit breaker: skip new-entry scanning/execution below

        found = await self._stage_hunt()
        evaluated = [self._stage_evaluate_ev(market, hunter) for market, hunter in found]
        for candidate in self._stage_rank([c for c in evaluated if c is not None]):
            approved_bet, risk_context = self._stage_risk_and_budget(candidate)
            if approved_bet > 0.0 and risk_context is not None:
                self._stage_execute(candidate, approved_bet, risk_context)
            if self._entries_exhausted():
                break


def _parse_utc(stamp: str) -> Optional[datetime]:
    """A Ledger time ("YYYY-MM-DD HH:MM:SS", UTC) as an aware datetime."""
    try:
        return datetime.strptime(str(stamp), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


def _default_log_func(ctx: WalletContext):
    """Bare log_func that just persists events to this wallet's own DB.

    This is what run_engine.py actually uses today (it calls
    run_market_monitor(ctx) with no log_func) — the dashboard no longer
    builds a richer one of its own; it now reads the same hunt_history rows
    back out via store/reader.py's query functions instead (see
    get_terminal_feed(), get_level_counts(), etc.). A future caller that
    wants different logging behavior can still pass its own log_func here.
    """
    from store import writer as store_writer

    def _log(level, asset_type, token_id, payload):
        store_writer.log_event(ctx.bridge, level, asset_type, token_id, payload, db_path=ctx.db_path)

    return _log


async def run_market_monitor(ctx: WalletContext, log_func=None, delay: float | None = None):
    """Canonical entrypoint for the trading monitor loop.

    log_func stays a separate, optional parameter (not a WalletContext field)
    because it's the caller's event-logging closure — it already captures
    ctx.db_path itself when persisting events (see ui/dashboard.py's
    _log_event), so the pipeline never needs to know about database paths
    directly. Omit it to fall back to a bare per-wallet logger.
    """
    if log_func is None:
        log_func = _default_log_func(ctx)
    pipeline = SequentialTradingPipeline(ctx=ctx, log_func=log_func, delay=delay)
    await pipeline.run_forever()
