import json
import os
from datetime import datetime

from store.db import open_db as _open_db
from trading.ledger import init_schema as init_ledger_schema
from trading.ledger_backfill import backfill_hunt_history

# Engine-side writes to trades.db: schema init plus everything the engine
# (and the dashboard's mode switch) writes. The dashboard's read surface
# lives in store/reader.py, which must not import this module.


def init_db(db_path: str):
    parent = os.path.dirname(db_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    with _open_db(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS hunt_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                level TEXT,
                asset_type TEXT,
                token_id TEXT,
                payload TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS paper_snapshots (
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                cash REAL,
                positions_value REAL,
                total_value REAL
            )
            """
        )

        # engine_status / engine_control / open_positions: the shared-state
        # tables that let the trading engine run as its own OS process,
        # separate from the Streamlit dashboard process, with no networking
        # between them — see run_engine.py and core/wallet_manager.py.
        # Single-writer-per-table by convention (not enforced by SQLite):
        # the engine process only ever writes engine_status/open_positions
        # and reads engine_control; the dashboard process is the reverse.
        # This avoids either side doing a read-modify-write that could
        # clobber a field the other process just wrote.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS engine_status (
                id                  INTEGER PRIMARY KEY CHECK (id = 1),
                updated_at          TEXT,
                current_balance     REAL,
                starting_balance    REAL,
                open_position_value REAL,
                unrealized_pnl      REAL,
                watch_only          INTEGER,
                venue               TEXT
            )
            """
        )
        # Added after engine_status first shipped.
        if "venue" not in {row[1] for row in conn.execute("PRAGMA table_info(engine_status)")}:
            conn.execute("ALTER TABLE engine_status ADD COLUMN venue TEXT")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS engine_control (
                id                     INTEGER PRIMARY KEY CHECK (id = 1),
                live_trading_requested INTEGER,
                updated_at             TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS open_positions (
                token_id         TEXT PRIMARY KEY,
                market_id        TEXT,
                side             TEXT,
                shares           REAL,
                initial_price    REAL,
                current_price    REAL,
                value            REAL,
                pnl_ratio        REAL,
                asset_type       TEXT,
                wang_edge_entry  REAL,
                wang_edge_now    REAL,
                wang_edge_delta  REAL
            )
            """
        )

        # WAL mode: readers (the dashboard process) never block the writer
        # (the engine process) and vice versa. Persists in the database
        # file's header, so this only needs to be set once — but init_db()
        # is called by both processes at startup, so issuing it here is
        # cheap and idempotent rather than a real per-connection cost.
        # Ledger tables (trades / positions) — see trading/ledger.py.
        init_ledger_schema(conn)

        conn.execute("PRAGMA journal_mode=WAL")

    # One-time copy of pre-Ledger trade history into the Ledger. Atomic and
    # marker-guarded, so a failed or interrupted run commits nothing and is
    # retried on the next init; it must never stop either process starting.
    try:
        backfill_hunt_history(db_path)
    except Exception as e:
        print(f"[LEDGER] hunt_history backfill failed (will retry on next start): {e}")


def insert_paper_snapshot(db_path: str, cash: float, positions_value: float):
    total_value = cash + positions_value
    try:
        with _open_db(db_path) as conn:
            conn.execute(
                "INSERT INTO paper_snapshots (cash, positions_value, total_value) VALUES (?, ?, ?)",
                (float(cash), float(positions_value), float(total_value)),
            )
    except Exception as e:
        print(f"[PAPER] DB error saving snapshot: {e}")


def write_engine_status(
    db_path: str, balance: float, starting_balance: float,
    position_value: float, unrealized_pnl: float, watch_only: bool,
    venue: str | None = None,
) -> None:
    """*venue* is the name of the Venue the engine trades on ("paper" for
    Dry run, "live" for Live run)."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        with _open_db(db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO engine_status "
                "(id, updated_at, current_balance, starting_balance, open_position_value, "
                " unrealized_pnl, watch_only, venue) VALUES (1, ?, ?, ?, ?, ?, ?, ?)",
                (ts, float(balance), float(starting_balance), float(position_value),
                 float(unrealized_pnl), int(bool(watch_only)), venue),
            )
    except Exception as e:
        print(f"[ENGINE-STATUS] DB error writing status: {e}")


def write_live_trading_requested(db_path: str, value: bool) -> None:
    """Dashboard-side write: the operator's requested trading mode, polled
    by the engine process once per loop tick (see run_forever())."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        with _open_db(db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO engine_control (id, live_trading_requested, updated_at) "
                "VALUES (1, ?, ?)",
                (int(bool(value)), ts),
            )
    except Exception as e:
        print(f"[ENGINE-CONTROL] DB error writing control: {e}")


def seed_live_trading_requested_if_absent(db_path: str, default_value: bool) -> None:
    """Initialize engine_control on first-ever startup only — INSERT OR
    IGNORE so an operator's existing preference is never clobbered by a
    later engine restart picking a fresh config-derived default."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        with _open_db(db_path) as conn:
            conn.execute(
                "INSERT OR IGNORE INTO engine_control (id, live_trading_requested, updated_at) "
                "VALUES (1, ?, ?)",
                (int(bool(default_value)), ts),
            )
    except Exception as e:
        print(f"[ENGINE-CONTROL] DB error seeding control: {e}")


def write_open_positions(db_path: str, positions: list, position_analytics: dict | None = None) -> None:
    """Wholesale replace (DELETE + INSERT in one transaction) — same
    overwrite-snapshot pattern as insert_paper_snapshot's caller, just for
    the current set of open positions instead of one aggregate row.

    `positions` is bridge.current_portfolio (a list of core.models.Position);
    `position_analytics` is bridge.position_analytics (Wang edge-decay/
    asset_type snapshots keyed by token_id, populated once per management
    cycle by PortfolioManager) — merged here into one row per position so
    the dashboard needs only a single read per render.
    """
    analytics = position_analytics or {}
    rows = []
    for p in positions:
        token_id = str(getattr(p, "token_id", "") or "")
        snapshot = analytics.get(token_id, {}) or {}
        rows.append((
            token_id,
            str(getattr(p, "market_id", "") or ""),
            str(getattr(p, "side", "") or ""),
            float(getattr(p, "shares", 0.0) or 0.0),
            float(getattr(p, "initial_price", 0.0) or 0.0),
            float(getattr(p, "current_price", 0.0) or 0.0),
            float(getattr(p, "value", 0.0) or 0.0),
            float(getattr(p, "pnl_ratio", 0.0) or 0.0),
            snapshot.get("asset_type"),
            snapshot.get("entry_wang_edge"),
            snapshot.get("current_wang_edge"),
            snapshot.get("edge_delta"),
        ))
    try:
        with _open_db(db_path) as conn:
            conn.execute("DELETE FROM open_positions")
            conn.executemany(
                "INSERT INTO open_positions "
                "(token_id, market_id, side, shares, initial_price, current_price, value, pnl_ratio, "
                " asset_type, wang_edge_entry, wang_edge_now, wang_edge_delta) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
    except Exception as e:
        print(f"[OPEN-POSITIONS] DB error writing positions: {e}")


def log_event(bridge, level, asset_type, token_id, payload, db_path: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    bridge.event_count += 1
    bridge.level_counts[str(level)] += 1

    if isinstance(payload, dict) and "ev" in payload:
        try:
            bridge.ev_samples.append(float(payload["ev"]))
            bridge.ev_samples = bridge.ev_samples[-300:]
        except Exception:
            pass

    payload_pretty = json.dumps(payload, ensure_ascii=False, sort_keys=True) if isinstance(payload, dict) else str(payload)
    print(f"[{ts}] [{level}] [{asset_type}] [{token_id}] {payload_pretty}")

    try:
        with _open_db(db_path) as conn:
            conn.execute(
                "INSERT INTO hunt_history (timestamp, level, asset_type, token_id, payload) VALUES (?, ?, ?, ?, ?)",
                (ts, str(level), str(asset_type), str(token_id), str(payload)),
            )
    except Exception as e:
        print(f"[DASHBOARD] Log DB error: {e}")

    if bridge.event_count - bridge.last_summary_at >= 10:
        bridge.last_summary_at = bridge.event_count
        live = bridge.level_counts.get("LIVE-TRADE", 0)
        dry = bridge.level_counts.get("DRY-RUN", 0)
        paper = bridge.level_counts.get("PAPER-TRADE", 0)
        avg_ev = sum(bridge.ev_samples) / len(bridge.ev_samples) if bridge.ev_samples else 0.0
        max_ev = max(bridge.ev_samples) if bridge.ev_samples else 0.0
        # TODO(log-noise): this periodic stdout dump (with its own "=" * 90
        # separators) duplicates data already in bridge and
        # isn't part of the DB-backed structured log flow — worth deciding
        # whether it earns its keep or should move behind a log-level flag.
        print("=" * 90)
        print(f"[PERF] events={bridge.event_count} | live={live} | dry={dry} | paper={paper}")
        print(f"[PERF] avg_ev={avg_ev:.4f} | max_ev={max_ev:.4f} | spent_today=${bridge.spent_today:.2f} | balance=${bridge.current_balance:.2f}")
        print(f"[PERF] level_mix={dict(bridge.level_counts)}")
        print("=" * 90)
