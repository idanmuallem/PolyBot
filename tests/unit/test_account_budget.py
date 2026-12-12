"""Account budget: reserve() -> Approved | Refused under one daily budget
(daily_limit_usd, max_daily_trades, the Stake max_bet_size_usd), the daily
reset and the restart restore from the Ledger."""
from datetime import datetime, timezone

import pytest

from core.bridge import DataBridge
from core.trading_config import TradingConfig
from trading.account import Account, Approved, Refused
from trading.fake_venue import FakeVenue


def _config(**overrides):
    values = dict(
        daily_limit_usd=15.0, max_bet_size_usd=3.0, max_daily_trades=10,
        min_trading_balance=5.0, trading_mode="dry_run",
    )
    values.update(overrides)
    return TradingConfig(**values)


def _account(bridge=None, cash=100.0, **config):
    return Account(
        active_venue=lambda: FakeVenue(cash=cash),
        bridge=bridge if bridge is not None else DataBridge(),
        config=_config(**config),
    )


def test_reserve_approves_the_stake():
    decision = _account(max_bet_size_usd=4.0).reserve()

    assert isinstance(decision, Approved)
    assert decision.usd == pytest.approx(4.0)


# ── Daily spend limit ────────────────────────────────────────────────────────

def test_reserve_caps_the_stake_at_what_is_left_of_the_budget():
    account = _account()
    account.record_fill(12.0)                              # $3 of $15 left
    assert account.reserve().usd == pytest.approx(3.0)

    account.record_fill(2.5)                               # $0.50 left
    assert account.reserve().usd == pytest.approx(0.5)


def test_reserve_refuses_once_the_budget_is_spent():
    account = _account()
    account.record_fill(15.0)

    decision = account.reserve()

    assert isinstance(decision, Refused)
    assert not decision
    assert decision.reason == "daily_limit_reached"
    assert decision.detail["spent_today"] == pytest.approx(15.0)


def test_spent_today_is_published_in_the_snapshot_and_bridge():
    bridge = DataBridge()
    account = _account(bridge=bridge)
    account.record_fill(2.5)
    account.record_fill(4.0)

    assert account.snapshot().spent_today == pytest.approx(6.5)
    assert bridge.spent_today == pytest.approx(6.5)


# ── Daily trade count ────────────────────────────────────────────────────────

def test_reserve_refuses_once_the_trade_count_is_reached():
    account = _account(max_daily_trades=2, daily_limit_usd=100.0)
    account.record_fill(1.0)
    account.record_fill(1.0)

    decision = account.reserve()

    assert isinstance(decision, Refused)
    assert decision.reason == "daily_trade_limit_would_be_exceeded"
    assert decision.detail["trades_today"] == 2


# ── Daily reset ──────────────────────────────────────────────────────────────

def test_daily_reset_clears_spend_and_trade_counts_on_a_new_utc_day():
    bridge = DataBridge()
    account = _account(bridge=bridge, max_daily_trades=1)
    day1 = datetime(2026, 10, 21, 23, 0, tzinfo=timezone.utc)
    account.daily_reset(day1)
    account.record_fill(15.0)

    assert account.daily_reset(day1.replace(hour=23, minute=59)) is False
    assert isinstance(account.reserve(), Refused)

    assert account.daily_reset(datetime(2026, 10, 22, 0, 1, tzinfo=timezone.utc)) is True
    assert account.reserve().usd == pytest.approx(3.0)
    assert account.snapshot().spent_today == 0.0
    assert bridge.spent_today == 0.0


# ── Watch-only ───────────────────────────────────────────────────────────────

def test_watch_only_while_cash_is_below_the_minimum_trading_balance():
    bridge = DataBridge()
    assert _account(bridge=bridge, cash=4.0).refresh().watch_only is True
    assert bridge.watch_only is True
    assert _account(bridge=bridge, cash=100.0).refresh().watch_only is False
    assert bridge.watch_only is False


# ── Restart: today's spend and trade count come back from the Ledger ─────────

def _restarted_account(ledger, bridge=None, **config):
    """A fresh Account over a Ledger that already holds today's entries,
    as after an engine restart."""
    return Account(
        active_venue=lambda: FakeVenue(cash=100.0),
        bridge=bridge if bridge is not None else DataBridge(),
        ledger=ledger,
        config=_config(**config),
    )


def _spend(ledger, strategy, usd, at):
    ledger.record_entry(token_id=f"{strategy}-{at}", condition_id=None, side="YES",
                        shares=usd / 0.5, price=0.5, venue="paper", strategy=strategy, at=at)


def test_a_restarted_account_resumes_todays_spend_from_the_ledger(tmp_path):
    from trading.ledger import Ledger
    ledger = Ledger(str(tmp_path / "trades.db"))
    now = datetime(2026, 10, 21, 15, 0, tzinfo=timezone.utc)
    _spend(ledger, "crypto", 12.0, "2026-10-21 09:00:00")
    _spend(ledger, "crypto", 1.0, "2026-10-21 10:00:00")
    _spend(ledger, "crypto", 9.0, "2026-10-20 23:59:59")         # yesterday (UTC)

    bridge = DataBridge()
    account = _restarted_account(ledger, bridge=bridge)
    account.daily_reset(now)

    assert account.snapshot().spent_today == pytest.approx(13.0)
    assert bridge.spent_today == pytest.approx(13.0)
    # $15 limit, $13 spent: $2 left of the $3 stake.
    assert account.reserve().usd == pytest.approx(2.0)
    account.record_fill(2.0)
    assert isinstance(account.reserve(), Refused)


def test_a_restarted_account_resumes_todays_trade_count_from_the_ledger(tmp_path):
    from trading.ledger import Ledger
    ledger = Ledger(str(tmp_path / "trades.db"))
    _spend(ledger, "crypto", 1.0, "2026-10-21 09:00:00")
    _spend(ledger, "arbitrage", 1.0, "2026-10-21 09:30:00")

    account = _restarted_account(ledger, max_daily_trades=2)
    account.daily_reset(datetime(2026, 10, 21, 15, 0, tzinfo=timezone.utc))

    # Every entry counts toward the one budget, an old arbitrage row too.
    assert account.reserve().reason == "daily_trade_limit_would_be_exceeded"


def test_the_first_refresh_keeps_the_restored_spend(tmp_path):
    from trading.ledger import Ledger
    ledger = Ledger(str(tmp_path / "trades.db"))
    _spend(ledger, "crypto", 6.0, "2026-10-21 09:00:00")
    bridge = DataBridge()
    account = _restarted_account(ledger, bridge=bridge)
    account.daily_reset(datetime(2026, 10, 21, 15, 0, tzinfo=timezone.utc))

    account.refresh()

    assert bridge.spent_today == pytest.approx(6.0)
