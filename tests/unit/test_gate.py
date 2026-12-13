"""Gate.can_enter: the entry-eligibility check for a market, backed by
Ledger holdings and the post-exit cooldown."""
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from freezegun import freeze_time

from core.models import MarketData
from trading.gate import MAX_EXIT_ATTEMPTS, Gate, Ok, Skip
from trading.ledger import Ledger


@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "trades.db")


@pytest.fixture
def ledger(db_path):
    return Ledger(db_path)


def _market(yes="tok1", no="tok1_no", condition_id="0xc1"):
    return MarketData(
        market_id=yes, asset_type="Crypto::BTCUSDT", strike_price=95_000.0,
        question="Will BTC exceed $95,000?", market_name="BTC market",
        initial_price=0.40, best_bid=0.40, best_ask=0.40, volume=1.0, no_market_id=no, condition_id=condition_id,
    )


def _buy(ledger, token_id, side, condition_id="0xc1", shares=10.0, price=0.40, venue="paper", **kw):
    ledger.record_entry(
        token_id=token_id, condition_id=condition_id, side=side, shares=shares,
        price=price, venue=venue, strategy=kw.pop("strategy", "crypto"), **kw,
    )


# ── Model markets ────────────────────────────────────────────────────────────

def test_unheld_market_may_be_entered(ledger):
    assert isinstance(Gate(ledger).can_enter(_market()), Ok)


def test_refuses_market_whose_no_side_is_held(ledger):
    """Regression (16bb257): a NO-side fill is held under the NO token, not
    the market's YES-canonical id, and used to slip past the held check."""
    _buy(ledger, "tok1_no", "NO")

    decision = Gate(ledger).can_enter(_market())

    assert isinstance(decision, Skip)
    assert decision.reason == "already_owned_in_portfolio"


def test_refuses_market_whose_yes_side_is_held(ledger):
    _buy(ledger, "tok1", "YES")
    assert Gate(ledger).can_enter(_market()).reason == "already_owned_in_portfolio"


def test_unrelated_holding_does_not_block(ledger):
    _buy(ledger, "other_tok", "YES", condition_id="0xother")
    assert isinstance(Gate(ledger).can_enter(_market()), Ok)


def test_already_held_survives_restart(db_path):
    """Regression: the in-memory held set reset on every restart while the
    holdings persisted, so a redeploy re-bought everything it held. A fresh
    Ledger and Gate over the same database still refuse."""
    _buy(Ledger(db_path), "tok1_no", "NO")

    decision = Gate(Ledger(db_path)).can_enter(_market())

    assert decision.reason == "already_owned_in_portfolio"


def test_refuses_backfilled_holding_with_no_condition_id(ledger):
    """Positions backfilled from hunt_history have condition_id=None, so a
    (condition_id, side) lookup misses them; the token match must not."""
    _buy(ledger, "tok1_no", "NO", condition_id=None)

    assert Gate(ledger).can_enter(_market()).reason == "already_owned_in_portfolio"


def test_refuses_by_condition_id_when_the_token_is_not_known(ledger):
    _buy(ledger, "some_no_token", "NO", condition_id="0xc1")

    assert Gate(ledger).can_enter(_market(no=None)).reason == "already_owned_in_portfolio"


def test_closed_position_no_longer_blocks(ledger):
    _buy(ledger, "tok1", "YES")
    ledger.record_exit(token_id="tok1", shares=10.0, price=0.50, reason="TAKE-PROFIT", venue="paper",
                       at="2020-01-01 00:00:00")  # long past its cooldown

    assert isinstance(Gate(ledger).can_enter(_market()), Ok)


def test_holdings_on_the_other_venue_do_not_block(ledger):
    _buy(ledger, "tok1", "YES", venue="paper")

    assert isinstance(Gate(ledger, venue_name_fn=lambda: "live").can_enter(_market()), Ok)
    assert isinstance(Gate(ledger, venue_name_fn=lambda: "paper").can_enter(_market()), Skip)


def test_no_ledger_holds_nothing():
    assert isinstance(Gate(None).can_enter(_market()), Ok)


# ── Post-exit cooldown ───────────────────────────────────────────────────────

def _sold(gate, token_id, reason="STOP-LOSS"):
    gate.record_exit_attempt(SimpleNamespace(token_id=token_id), sold=True, reason=reason)


@freeze_time("2026-06-02T00:00:00+00:00")
def test_refuses_inside_the_post_exit_cooldown_on_either_token(ledger):
    for token in ("tok1", "tok1_no"):
        gate = Gate(ledger)
        _sold(gate, token)
        decision = gate.can_enter(_market())
        assert isinstance(decision, Skip)
        assert decision.reason == "exit_cooldown"
        assert decision.detail == {"until": str(datetime(2026, 6, 3, tzinfo=timezone.utc))}


@pytest.mark.parametrize("reason", [
    "TAKE-PROFIT", "STOP-LOSS", "PORTFOLIO-CULL", "OPPORTUNITY-SWAP",
])
def test_every_exit_starts_a_24h_cooldown(ledger, reason):
    gate = Gate(ledger)
    with freeze_time("2026-06-02T00:00:00+00:00"):
        _sold(gate, "tok1", reason)
        assert gate.exit_cooldown_until("tok1") == datetime(2026, 6, 3, tzinfo=timezone.utc)
    with freeze_time("2026-06-02T23:59:00+00:00"):
        assert gate.can_enter(_market()).reason == "exit_cooldown"
    with freeze_time("2026-06-03T01:00:00+00:00"):
        assert gate.exit_cooldown_until("tok1") is None
        assert isinstance(gate.can_enter(_market()), Ok)


def test_failed_exit_starts_no_cooldown(ledger):
    gate = Gate(ledger)
    gate.record_exit_attempt(SimpleNamespace(token_id="tok1"), sold=False, reason="STOP-LOSS")
    assert gate.exit_cooldown_until("tok1") is None


def test_buy_exit_rebuy_churn_is_refused_until_the_cooldown_ends(ledger):
    """Regression (8e9b2d5): after an exit, an oscillating EV
    estimate re-bought the market it had just sold. The position is closed,
    so only the cooldown stands between exit and re-buy."""
    gate = Gate(ledger)

    with freeze_time("2026-06-02T00:00:00+00:00"):
        _buy(ledger, "tok1", "YES")
        assert gate.can_enter(_market()).reason == "already_owned_in_portfolio"

        ledger.record_exit(token_id="tok1", shares=10.0, price=0.30, reason="STOP-LOSS", venue="paper")
        _sold(gate, "tok1")
        assert gate.can_enter(_market()).reason == "exit_cooldown"

    with freeze_time("2026-06-03T00:00:01+00:00"):  # window over
        assert isinstance(gate.can_enter(_market()), Ok)


# ── Legacy holdings ──────────────────────────────────────────────────────────

def test_a_holding_tagged_with_the_retired_arbitrage_strategy_still_blocks_entry(ledger):
    _buy(ledger, "tok1", "YES", strategy="arbitrage")

    assert Gate(ledger).can_enter(_market()).reason == "already_owned_in_portfolio"


# ── can_exit: exit attempt cap ───────────────────────────────────────────────

def _position(token_id="tok1"):
    return SimpleNamespace(token_id=token_id, shares=10.0, current_price=0.30, side="YES")


def test_dead_position_is_refused_after_five_failed_exits(ledger):
    """Regression (98748ae): a position whose market vanished can never
    sell, and was retried every tick (~2,000 times in one incident). After
    five failed attempts, whichever exit path made them, the Gate refuses."""
    gate = Gate(ledger)
    pos = _position("dead_tok")

    gave_up = [gate.record_exit_attempt(pos, sold=False, reason=reason)
               for reason in ("STOP-LOSS", "PORTFOLIO-CULL", "OPPORTUNITY-SWAP", "STOP-LOSS")]
    assert gave_up == [False] * 4
    assert isinstance(gate.can_exit(pos), Ok)

    assert gate.record_exit_attempt(pos, sold=False, reason="PORTFOLIO-CULL") is True
    decision = gate.can_exit(pos)
    assert isinstance(decision, Skip)
    assert decision.reason == "exit_attempts_exhausted"
    assert isinstance(gate.can_exit(_position("other_tok")), Ok)


# ── Post-exit cooldown and exit attempts survive a restart (#77) ─────────────

@freeze_time("2026-06-02T12:00:00+00:00")
@pytest.mark.parametrize("reason", ["STOP-LOSS", "TAKE-PROFIT"])
def test_cooldown_survives_restart_for_every_exit_reason(ledger, db_path, reason):
    _buy(ledger, "tok1", "YES")
    ledger.record_exit(token_id="tok1", shares=10.0, price=0.30, reason=reason, venue="paper",
                       at="2026-06-02 06:00:00")

    decision = Gate(Ledger(db_path)).can_enter(_market())  # a restarted Gate

    assert isinstance(decision, Skip) and decision.reason == "exit_cooldown"


@freeze_time("2026-06-02T12:00:00+00:00")
def test_cooldown_survives_restart_for_no_side_exit(ledger, db_path):
    _buy(ledger, "tok1_no", "NO")
    ledger.record_exit(token_id="tok1_no", shares=10.0, price=0.30, reason="STOP-LOSS", venue="paper",
                       at="2026-06-02 06:00:00")

    assert Gate(Ledger(db_path)).can_enter(_market()).reason == "exit_cooldown"


@freeze_time("2026-06-02T12:00:00+00:00")
def test_partial_sale_starts_no_cooldown_after_restart(ledger, db_path):
    _buy(ledger, "tok1", "YES", shares=10.0)
    ledger.record_exit(token_id="tok1", shares=4.0, price=0.60, reason="TAKE-PROFIT", venue="paper",
                       at="2026-06-02 11:00:00")

    assert Gate(Ledger(db_path)).can_enter(_market()).reason == "already_owned_in_portfolio"
    assert Gate(Ledger(db_path)).exit_cooldown_until("tok1") is None


@freeze_time("2026-06-02T12:00:00+00:00")
def test_partial_sale_before_resolution_starts_no_cooldown(ledger, db_path):
    _buy(ledger, "tok1", "YES", shares=10.0)
    ledger.record_exit(token_id="tok1", shares=4.0, price=0.60, reason="TAKE-PROFIT", venue="paper",
                       at="2026-06-02 06:00:00")
    ledger.record_resolution(token_id="tok1", shares=6.0, payout_price=1.0, venue="paper", at="2026-06-02 07:00:00")

    assert Gate(Ledger(db_path)).exit_cooldown_until("tok1") is None


def test_cooldown_ends_24h_after_the_recorded_exit(ledger, db_path):
    _buy(ledger, "tok1", "YES")
    ledger.record_exit(token_id="tok1", shares=10.0, price=0.30, reason="STOP-LOSS", venue="paper",
                       at="2026-06-02 06:00:00")

    with freeze_time("2026-06-03T05:59:00+00:00"):
        assert Gate(Ledger(db_path)).can_enter(_market()).reason == "exit_cooldown"
    with freeze_time("2026-06-03T06:01:00+00:00"):
        assert isinstance(Gate(Ledger(db_path)).can_enter(_market()), Ok)


def test_cooldown_is_measured_against_an_injected_clock(ledger, db_path):
    _buy(ledger, "tok1", "YES")
    ledger.record_exit(token_id="tok1", shares=10.0, price=0.30, reason="STOP-LOSS", venue="paper",
                       at="2020-01-01 00:00:00")
    clock = lambda: datetime(2020, 1, 1, 5, tzinfo=timezone.utc)  # noqa: E731

    assert Gate(Ledger(db_path), clock=clock).can_enter(_market()).reason == "exit_cooldown"


def test_exit_cooldown_ignores_exits_on_the_other_venue(ledger, db_path):
    _buy(ledger, "tok1", "YES", venue="live")
    ledger.record_exit(token_id="tok1", shares=10.0, price=0.30, reason="STOP-LOSS", venue="live",
                       at="2026-06-02 06:00:00")

    with freeze_time("2026-06-02T12:00:00+00:00"):
        gate = Gate(Ledger(db_path), venue_name_fn=lambda: "paper")
        assert isinstance(gate.can_enter(_market()), Ok)


def test_exit_attempt_counts_survive_restart(ledger, db_path):
    position = {"token_id": "dead_tok"}
    gate = Gate(ledger)
    for _ in range(MAX_EXIT_ATTEMPTS):
        gate.record_exit_attempt(position, sold=False, reason="STOP-LOSS")

    restarted = Gate(Ledger(db_path))
    decision = restarted.can_exit(position)
    assert isinstance(decision, Skip) and decision.reason == "exit_attempts_exhausted"


def test_successful_sale_clears_persisted_attempts(ledger, db_path):
    position = {"token_id": "flaky_tok"}
    gate = Gate(ledger)
    gate.record_exit_attempt(position, sold=False, reason="STOP-LOSS")
    gate.record_exit_attempt(position, sold=True, reason="STOP-LOSS", closed=False)

    restarted = Gate(Ledger(db_path))
    for _ in range(MAX_EXIT_ATTEMPTS - 1):
        assert restarted.record_exit_attempt(position, sold=False, reason="STOP-LOSS") is False
    assert isinstance(restarted.can_exit(position), Ok)
