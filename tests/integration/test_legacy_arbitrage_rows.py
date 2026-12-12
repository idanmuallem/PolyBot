"""A database written while arbitrage still ran keeps loading: the dashboard
queries and the restart restore read its old arbitrage rows without error
(no schema change, no migration)."""
import json
import sqlite3
from datetime import datetime, timezone

import pytest

import store.reader as sr
import store.writer as sw
from core.bridge import DataBridge
from core.runtime_env import restore_wallet_state
from core.trading_config import TradingConfig
from core.wallet_context import WalletContext
from trading.ledger import Ledger

TODAY = datetime.now(timezone.utc).strftime("%Y-%m-%d")


@pytest.fixture
def legacy_db(tmp_path):
    """Ledger and hunt_history rows as the retired arbitrage strategy wrote
    them: strategy "arbitrage", a group_id on every row, ARBITRAGE-* reasons
    and STRATEGY-LEG log rows."""
    db = str(tmp_path / "trades.db")
    sw.init_db(db)
    with sqlite3.connect(db) as conn:
        conn.executemany(
            "INSERT INTO positions (id, venue, strategy, token_id, condition_id, side, asset_type, "
            "market_name, shares, entry_price, group_id, opened_at, closed_at, status, realized_pnl) "
            "VALUES (?, 'paper', 'arbitrage', ?, ?, ?, 'Arbitrage::EventSum', ?, ?, ?, 'event_sum:evt1', "
            "?, ?, ?, ?)",
            [
                (1, "legA", "0xa", "YES", "Leg A", 20.0, 0.30, f"{TODAY} 09:00:00", None, "open", 0.0),
                (2, "legB", "0xb", "NO", "Leg B", 0.0, 0.40, f"{TODAY} 09:00:00",
                 f"{TODAY} 11:00:00", "closed", 1.0),
            ],
        )
        conn.executemany(
            "INSERT INTO trades (timestamp, venue, strategy, kind, reason, position_id, token_id, "
            "condition_id, side, market_name, shares, price, amount_usd, entry_price, realized_pnl, "
            "confirmed, group_id) VALUES (?, 'paper', 'arbitrage', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, "
            "'event_sum:evt1')",
            [
                (f"{TODAY} 09:00:00", "BUY", None, 1, "legA", "0xa", "YES", "Leg A", 20.0, 0.30, 6.0, 0.30, None),
                (f"{TODAY} 09:00:00", "BUY", None, 2, "legB", "0xb", "NO", "Leg B", 10.0, 0.40, 4.0, 0.40, None),
                (f"{TODAY} 11:00:00", "SELL", "ARBITRAGE-UNWIND", 2, "legB", "0xb", "NO", "Leg B",
                 10.0, 0.50, 5.0, 0.40, 1.0),
            ],
        )
        conn.execute(
            "INSERT INTO hunt_history (timestamp, level, asset_type, token_id, payload) VALUES (?, ?, ?, ?, ?)",
            (f"{TODAY} 09:00:00", "STRATEGY-LEG", "Arbitrage::EventSum", "legA",
             json.dumps({"strategy_type": "arbitrage", "group_id": "event_sum:evt1", "edge": 0.05})),
        )
    return db


def test_dashboard_queries_read_old_arbitrage_rows(legacy_db):
    assert [p.token_id for p in Ledger(legacy_db).open_positions()] == ["legA"]
    assert sr.get_position_market_names(legacy_db) == {"legA": "Leg A"}
    assert sr.get_closed_trade_deltas(legacy_db) == [pytest.approx(0.10)]
    assert sr.get_trade_stats(legacy_db)

    transactions = sr.fetch_transactions(legacy_db, limit=10)
    assert len(transactions) == 3

    history = sr.fetch_latest_history(legacy_db, limit=10)
    assert history.iloc[0]["Strategy"] == "arbitrage"


def test_restart_restore_reads_old_arbitrage_rows(legacy_db):
    ctx = WalletContext(wallet_id="w", config=TradingConfig(), bridge=DataBridge(), db_path=legacy_db)

    restored = restore_wallet_state(ctx)

    # Both legs' entry fills happened today and still count as today's spend.
    assert restored["spent_today"] == pytest.approx(10.0)
    assert sr.restore_runtime_state(legacy_db, fallback_starting_balance=500.0)["spent_today"] == pytest.approx(10.0)
    assert Ledger(legacy_db).holding("legA").strategy == "arbitrage"
