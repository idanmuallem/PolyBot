"""Forward calibration scores every entry on its market's final outcome,
whether or not the position was still held when the market resolved.
Gamma is faked; no network."""
import sqlite3

import pytest

from scripts.forward_calibration import (
    calibration,
    forward_calibration,
    gamma_outcome,
    load_entries,
    score_entries,
)
from store.writer import init_db
from trading.ledger import Ledger


@pytest.fixture
def db_path(tmp_path):
    path = str(tmp_path / "trades.db")
    init_db(path)
    return path


def _log_track(db_path, token_id, timestamp, **payload):
    # Same shape the engine writes: str(payload), see store/writer.py.
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO hunt_history (timestamp, level, asset_type, token_id, payload) "
            "VALUES (?, 'TRACK', 'Crypto', ?, ?)",
            (timestamp, token_id, str(payload)),
        )


def _open(ledger, token_id, condition_id, price=0.5, shares=10.0, at="2026-12-01 10:00:00"):
    ledger.record_entry(
        token_id=token_id, condition_id=condition_id, side="YES", shares=shares,
        price=price, venue="paper", strategy="crypto", at=at,
    )


def _entry(token_id, condition_id, pre_prob=0.6, market_prob=0.5):
    return {
        "token_id": token_id,
        "condition_id": condition_id,
        "pre_prob": pre_prob,
        "market_prob": market_prob,
    }


def test_entry_is_scored_on_its_resolved_market_and_unresolved_is_pending():
    outcomes = {"0xresolved": 1.0, "0xopen": None}
    entries = [_entry("tok-a", "0xresolved"), _entry("tok-b", "0xopen")]

    result = score_entries(entries, lookup_outcome=outcomes.get)

    assert [(e["token_id"], e["outcome"]) for e in result["scored"]] == [("tok-a", 1.0)]
    assert [e["token_id"] for e in result["pending"]] == ["tok-b"]


def test_each_market_is_looked_up_once_however_many_entries_it_has():
    looked_up = []

    def lookup(condition_id):
        looked_up.append(condition_id)
        return {"0xresolved": 1.0, "0xopen": None}[condition_id]

    entries = [_entry("tok-a", "0xresolved"), _entry("tok-b", "0xresolved"),
               _entry("tok-c", "0xopen"), _entry("tok-d", "0xopen")]
    result = score_entries(entries, lookup_outcome=lookup)

    assert sorted(looked_up) == ["0xopen", "0xresolved"]
    assert len(result["scored"]) == 2 and len(result["pending"]) == 2


def _fake_gamma(markets_by_condition):
    """A Gamma /markets getter over fixture markets, keyed by condition id."""
    def get_json(url, params):
        assert url.endswith("/markets")
        market = markets_by_condition.get(params["condition_ids"])
        return [market] if market else []
    return get_json


def _market(closed, outcome_prices, outcomes='["Yes", "No"]'):
    # Gamma encodes both lists as JSON strings.
    return {"closed": closed, "outcomes": outcomes, "outcomePrices": outcome_prices}


def test_gamma_outcome_reads_the_resolved_side_and_leaves_open_markets_pending():
    get_json = _fake_gamma({
        "0xyes": _market(True, '["1", "0"]'),
        "0xno": _market(True, '["0", "1"]'),
        "0xflipped": _market(True, '["1", "0"]', outcomes='["No", "Yes"]'),
        "0xopen": _market(False, '["0.55", "0.45"]'),
    })

    assert gamma_outcome("0xyes", get_json=get_json) == 1.0
    assert gamma_outcome("0xno", get_json=get_json) == 0.0
    assert gamma_outcome("0xflipped", get_json=get_json) == 0.0
    assert gamma_outcome("0xopen", get_json=get_json) is None
    assert gamma_outcome("0xunknown", get_json=get_json) is None


def test_entry_without_condition_id_is_unmatched_not_looked_up():
    def lookup(condition_id):
        raise AssertionError(f"looked up {condition_id!r}")

    result = score_entries([_entry("tok-x", None)], lookup_outcome=lookup)

    assert result["scored"] == [] and result["pending"] == []
    assert [e["token_id"] for e in result["unmatched"]] == ["tok-x"]


def test_entry_closed_early_by_take_profit_loads_with_its_condition_id(db_path):
    ledger = Ledger(db_path)
    _open(ledger, "tok-a", "0xcond-a")
    _log_track(db_path, "tok-a", "2026-12-01 10:00:00",
               pre_prob=0.62, market_price_yes=0.5, post_prob=0.55,
               entry_k=0.4, model_used="first_passage", spot=97000.0, tte_days=3.0)
    ledger.record_exit(token_id="tok-a", shares=10.0, price=0.65,
                       reason="TAKE-PROFIT", venue="paper", at="2026-12-02 10:00:00")

    entries = load_entries(db_path)

    assert len(entries) == 1
    entry = entries[0]
    assert entry["token_id"] == "tok-a"
    assert entry["condition_id"] == "0xcond-a"
    assert entry["pre_prob"] == 0.62
    assert entry["market_prob"] == 0.5
    assert entry["entry_k"] == 0.4


def test_calibration_compares_brain_and_market_on_scored_entries():
    # Worked example: brain errs 0.2 and 0.3, market 0.5 and 0.6.
    scored = [
        {**_entry("tok-a", "0xa", pre_prob=0.8, market_prob=0.5), "outcome": 1.0},
        {**_entry("tok-b", "0xb", pre_prob=0.3, market_prob=0.6), "outcome": 0.0},
    ]

    stats = calibration(scored)

    assert stats["n"] == 2
    assert stats["n_yes"] == 1
    assert stats["brain_brier"] == pytest.approx(0.065)
    assert stats["market_brier"] == pytest.approx(0.305)
    assert stats["brain_closer"] == 2


def test_report_scores_early_exits_and_keeps_realized_pnl_separate(db_path):
    ledger = Ledger(db_path)
    # Entered at 0.50, sold by take-profit at 0.65: +1.50 realised, then the
    # market resolved NO - a winning trade on a wrong call.
    _open(ledger, "tok-a", "0xcond-a", price=0.5, shares=10.0)
    _log_track(db_path, "tok-a", "2026-12-01 10:00:00", pre_prob=0.7, market_price_yes=0.5)
    ledger.record_exit(token_id="tok-a", shares=10.0, price=0.65,
                       reason="TAKE-PROFIT", venue="paper", at="2026-12-02 10:00:00")
    # Still held, market not resolved yet.
    _open(ledger, "tok-b", "0xcond-b", at="2026-12-03 10:00:00")
    _log_track(db_path, "tok-b", "2026-12-03 10:00:00", pre_prob=0.6, market_price_yes=0.45)

    report = forward_calibration(db_path, lookup_outcome={"0xcond-a": 0.0}.get)

    assert [e["token_id"] for e in report["scored"]] == ["tok-a"]
    assert [e["token_id"] for e in report["pending"]] == ["tok-b"]
    assert report["calibration"]["n"] == 1
    assert report["calibration"]["brain_brier"] == pytest.approx(0.49)
    assert report["realized_pnl"] == pytest.approx(1.5)
