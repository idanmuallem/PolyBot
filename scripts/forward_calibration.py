"""Forward calibration: score every dry-run entry against its market's final
outcome and re-run the divergence-vs-correctness analysis on FORWARD data.

This is the tool the whole dry-run exists to feed. Phase 1/3 could only use
historical data that was 94% NO (far-OTM), which couldn't validate a distrust
mechanism. As the dry-run accumulates entries whose markets resolve, this
script reconstructs (brain_prob, market_prob, outcome) per entry and reports
whether the brain's divergence from the market predicts correctness - the
question entry_k's value should eventually be set from.

How the data is joined (see trading/decision_pipeline.py and trading/ledger.py):
  - Entry: a "TRACK" hunt_history row per executed entry, payload carrying
    pre_prob (brain raw), market_price_yes (market implied prob at entry),
    post_prob, entry_k, model_used, spot, tte_days.
  - Market: the entry's condition id, from the Ledger's positions row with
    the same token_id.
  - Outcome: the market's resolution, looked up on Gamma by condition id.
    An entry counts whether or not its position was still held when the
    market resolved (take-profit and stop-loss exits are scored too); one
    whose market has not resolved yet is listed as pending.

Realised P&L (all closes, from the Ledger) is reported as a separate number.

Usage:
    python scripts/forward_calibration.py [path/to/trades.db]

Reads the DB and calls Gamma; writes nothing beyond the Ledger's idempotent
schema check.
"""
import ast
import json
import os
import sqlite3
import sys

import numpy as np

# Run as `python scripts/forward_calibration.py`: make the repo importable.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trading.ledger import Ledger  # noqa: E402


def _parse_payload(text) -> dict:
    # Mirror trading/ledger_backfill.parse_payload: rows are stored as
    # str(payload) (Python repr, single-quoted), NOT json.dumps - so json
    # fails and ast.literal_eval is the real path. Try both for safety.
    if isinstance(text, dict):
        return text
    s = str(text or "").strip()
    if not s:
        return {}
    try:
        return json.loads(s)
    except Exception:
        try:
            return ast.literal_eval(s)
        except Exception:
            return {}


def load_entries(db_path: str) -> list[dict]:
    """Every executed entry's snapshot (one TRACK row each), with its
    market's condition id from the Ledger's positions table. Entries logged
    before the forward-calibration fields existed are left out."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        tracks = conn.execute(
            "SELECT timestamp, token_id, payload FROM hunt_history "
            "WHERE level = 'TRACK' ORDER BY timestamp ASC, id ASC"
        ).fetchall()
        # A token belongs to exactly one market, so token -> condition id.
        condition_by_token = {
            r["token_id"]: r["condition_id"]
            for r in conn.execute(
                "SELECT token_id, condition_id FROM positions "
                "WHERE condition_id IS NOT NULL AND condition_id != ''"
            )
        }
    finally:
        conn.close()

    entries = []
    for r in tracks:
        payload = _parse_payload(r["payload"])
        pre = payload.get("pre_prob")
        mkt = payload.get("market_price_yes")
        if pre is None or mkt is None:
            continue
        entries.append({
            "timestamp": r["timestamp"],
            "token_id": r["token_id"],
            "condition_id": condition_by_token.get(r["token_id"]),
            "side": payload.get("side"),
            "pre_prob": float(pre),
            "market_prob": float(mkt),
            "post_prob": float(payload.get("post_prob", np.nan)),
            "entry_k": payload.get("entry_k"),
            "model_used": payload.get("model_used"),
            "spot": payload.get("spot"),
            "tte_days": payload.get("tte_days"),
        })
    return entries


GAMMA_MARKETS_URL = "https://gamma-api.polymarket.com/markets"


def _requests_get_json(url, params):
    import requests
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    return resp.json()


def gamma_outcome(condition_id: str, get_json=_requests_get_json):
    """The market's final outcome on Gamma: 1.0 if YES won, 0.0 if NO won,
    None while it is open, unknown or not settled to a winner.

    A resolved market is closed with its winning outcome priced at 1."""
    markets = get_json(GAMMA_MARKETS_URL, {"condition_ids": condition_id, "closed": "true"})
    if not markets:
        return None
    market = markets[0]
    if not market.get("closed"):
        return None
    try:
        outcomes = [str(o).lower() for o in json.loads(market.get("outcomes") or "[]")]
        prices = [float(p) for p in json.loads(market.get("outcomePrices") or "[]")]
        yes_price = prices[outcomes.index("yes")]
    except (ValueError, IndexError, TypeError):
        return None
    if yes_price >= 0.99:
        return 1.0
    if yes_price <= 0.01:
        return 0.0
    return None


def score_entries(entries, lookup_outcome) -> dict:
    """Join each entry to its market's final outcome.

    lookup_outcome(condition_id) returns 1.0 (resolved YES), 0.0 (resolved
    NO) or None (not resolved yet). An entry is scored whether or not its
    position was still held at resolution; an unresolved one is pending; one
    with no known condition id is unmatched and never looked up. Each
    condition id is looked up once, however many entries share it.
    """
    scored, pending, unmatched = [], [], []
    outcomes: dict = {}
    for entry in entries:
        condition_id = entry.get("condition_id")
        if not condition_id:
            unmatched.append(entry)
            continue
        if condition_id not in outcomes:
            outcomes[condition_id] = lookup_outcome(condition_id)
        outcome = outcomes[condition_id]
        if outcome is None:
            pending.append(entry)
        else:
            scored.append({**entry, "outcome": float(outcome)})
    return {"scored": scored, "pending": pending, "unmatched": unmatched}


def calibration(scored) -> dict:
    """Divergence vs correctness over scored entries: does the brain's raw
    probability land closer to the outcome than the market's did at entry?"""
    pre = np.array([e["pre_prob"] for e in scored], dtype=float)
    mkt = np.array([e["market_prob"] for e in scored], dtype=float)
    out = np.array([e["outcome"] for e in scored], dtype=float)
    closer = np.abs(pre - out) < np.abs(mkt - out)

    def tilt(mask):
        return {"n": int(mask.sum()), "brain_closer": int(closer[mask].sum())}

    return {
        "n": len(scored),
        "n_yes": int(out.sum()),
        "brain_brier": float(np.mean((pre - out) ** 2)),
        "market_brier": float(np.mean((mkt - out) ** 2)),
        "brain_signed_error": float(np.mean(pre - out)),
        "market_signed_error": float(np.mean(mkt - out)),
        "brain_closer": int(closer.sum()),
        "bullish": tilt(pre > mkt),
        "bearish": tilt(pre < mkt),
    }


def forward_calibration(db_path: str, lookup_outcome) -> dict:
    """Score every entry in db_path on its market's outcome, and report the
    realised P&L of all closes as a separate number: whether the model was
    right and whether trading made money are different questions."""
    result = score_entries(load_entries(db_path), lookup_outcome)
    result["calibration"] = calibration(result["scored"]) if result["scored"] else None
    result["realized_pnl"] = Ledger(db_path).realized_pnl()
    return result


def print_report(report: dict) -> None:
    print(f"Entries: {len(report['scored'])} scored, {len(report['pending'])} pending "
          f"(market not resolved yet), {len(report['unmatched'])} unmatched "
          f"(no condition id in the Ledger)\n")

    stats = report["calibration"]
    if stats is None:
        print("No entry's market has resolved yet - nothing to score. This is "
              "expected early in a dry-run; re-run once entered markets resolve.")
    else:
        n, n_yes = stats["n"], stats["n_yes"]
        print(f"=== Calibration (n={n} scored entries, {n_yes} YES / {n - n_yes} NO) ===\n")
        print(f"Brain raw  Brier = {stats['brain_brier']:.5f}")
        print(f"Market     Brier = {stats['market_brier']:.5f}")
        print(f"Brain mean signed error = {stats['brain_signed_error']:+.5f}")
        print(f"Market mean signed error = {stats['market_signed_error']:+.5f}\n")
        print(f"Brain closer to outcome than market: {stats['brain_closer']}/{n} "
              f"({100 * stats['brain_closer'] / n:.1f}%)")
        for label, key in (("brain > market (bullish tilt)", "bullish"),
                           ("brain < market (bearish tilt)", "bearish")):
            t = stats[key]
            if t["n"] == 0:
                print(f"  {label}: n=0")
                continue
            print(f"  {label}: n={t['n']}  brain_closer={100 * t['brain_closer'] / t['n']:.1f}%")
        if n < 30:
            print("\nNOTE: n < 30 - not enough scored entries to draw any "
                  "conclusion yet. Keep the dry-run running.")
        if n_yes < 5 or (n - n_yes) < 5:
            print("NOTE: outcome mix is lopsided (need both YES and NO "
                  "resolutions) - divergence-direction results are unreliable "
                  "until both sides accumulate, same confound as the historical backtest.")

    print(f"\n=== Realised P&L (all closes, separate from calibration) ===\n"
          f"Realised P&L = {report['realized_pnl']:+.2f} USD")


def main():
    db_path = sys.argv[1] if len(sys.argv) > 1 else "trades.db"
    if not os.path.exists(db_path):
        print(f"Could not find {db_path}.")
        print("Point this at the live trades DB (e.g. /app/trades.db on the instance).")
        return
    try:
        report = forward_calibration(db_path, lookup_outcome=gamma_outcome)
    except sqlite3.OperationalError as exc:
        print(f"Could not read {db_path}: {exc}")
        print("Point this at the live trades DB (e.g. /app/trades.db on the instance).")
        return
    print_report(report)


if __name__ == "__main__":
    main()
