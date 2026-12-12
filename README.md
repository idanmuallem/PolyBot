
# PolyBot — Quantitative Arbitrage Terminal for Polymarket

[![Deploy](https://github.com/idanmuallem/PolyBot/actions/workflows/deploy.yml/badge.svg)](https://github.com/idanmuallem/PolyBot/actions/workflows/deploy.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-2a78d6?logo=python&logoColor=white)
![Docker](https://img.shields.io/badge/docker-ready-2a78d6?logo=docker&logoColor=white)
![Streamlit](https://img.shields.io/badge/dashboard-streamlit-eb6834?logo=streamlit&logoColor=white)
![AWS](https://img.shields.io/badge/deploy-AWS%20EC2-eda100?logo=amazonaws&logoColor=white)

A fully automated trading bot that hunts [Polymarket](https://polymarket.com) prediction markets for positive expected-value opportunities, evaluates them with domain-specific pricing models, and executes risk-managed trades — all surfaced through a live Streamlit dashboard.

---

## Table of Contents

- [Overview](#overview)
- [Screenshots](#screenshots)
- [Sample Charts](#sample-charts)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Arbitrage Strategy — Isolation Status](#arbitrage-strategy--isolation-status-and-gated-entry-points)
- [Getting Started](#getting-started)
- [Configuration](#configuration)
- [Running the Dashboard](#running-the-dashboard)
- [Trading Modes](#trading-modes)
- [Running Tests](#running-tests)
- [Deployment](#deployment)
- [Environment Variables Reference](#environment-variables-reference)

---

## Overview

PolyBot scans Polymarket's prediction markets for mispriced contracts using real-world reference data (crypto spot prices today; macroeconomic indicators as a minimal second topic). When it finds a market where the on-chain price diverges from its fair-value estimate by more than the configured EV threshold, it enters a position — subject to daily budget limits, bankroll controls, and take-profit/stop-loss guards.

**Key capabilities:**

- Market discovery for crypto, with a minimal macro (economy) topic showing how to add more
- Domain-specific fair-value models (Black-Scholes / first-passage for crypto, normal-distribution for economy)
- Kelly-criterion-based position sizing with hard budget caps
- Dry-run (virtual balance) and live-trading modes via a single `TRADING_MODE` switch
- Real-time dashboard with equity curve, open positions, and EV distribution
- Docker-based deployment to AWS EC2 via GitHub Actions CI/CD

---

## Screenshots

Captured from the live dashboard running in `TRADING_MODE=dry_run`. Balance, P&L, and position-size figures are redacted (blurred) — everything else (scan log, EV charts, market names, activity breakdown) is the real, unedited UI.

**Hunter** — live scan log with EV/Wang-edge coloring, rejection reasons, and the raw terminal feed:

![Hunter view](docs/images/dashboard-hunter.png)

**Portfolio** — open positions and per-market EV distribution:

![Portfolio view](docs/images/dashboard-portfolio.png)

**Balance** — deposits, holdings, and the paper equity curve:

![Balance view](docs/images/dashboard-balance.png)

---

## Sample Charts

Illustrative charts built from synthetic data (not a live account) showing the shape of what the **Balance** and **Portfolio** dashboard views track over time:

| Equity Curve | Expected-Value Distribution |
|---|---|
| ![Sample equity curve](docs/images/sample-equity-curve.png) | ![Sample EV distribution](docs/images/sample-ev-distribution.png) |
| Cumulative account equity across trades, with drawdown and recovery. | Each scanned opportunity's EV; blue clears `MIN_EV`, red is skipped. |

---

## Architecture

Each wallet runs as a fully isolated unit — its own `TradingConfig`, its own live state (`DataBridge`), its own SQLite trade history — bundled into a `WalletContext`. The trading engine (`run_engine.py`) and the Streamlit dashboard (`ui/dashboard.py`) run as two separate OS processes in the same container, sharing state only through `trades.db` (WAL mode) — the engine writes, the dashboard reads. `core/wallet_manager.py`'s `build_wallet_runtime()` is the shared step that wires one `WalletContext`'s runtime components (Ledger, Venues, executor, scanner, portfolio manager); the pipeline builds the Account (cash, drawdown breaker and the daily budget: spend limits and trade counts, seeded from the Ledger on start) and shares one Gate (may this market be entered or exited) with the portfolio manager; `run_engine.py` is currently its only caller. There is no multi-wallet orchestrator today — an earlier `WalletManager` class that registered and ran several `WalletContext`s concurrently was removed as dead code (zero callers); reintroducing multi-wallet support would mean rebuilding that registry/orchestration layer on top of `build_wallet_runtime()`.

```mermaid
flowchart TD
    subgraph IO[" "]
        direction LR
        DASH["Streamlit Dashboard<br/>(reads trades.db)"]
        ENGINE["run_engine.py<br/>(writes trades.db)"]
    end

    WC["WalletContext<br/>config + DataBridge + db_path"]
    DASH --> WC
    ENGINE --> WC

    subgraph PIPE["SequentialTradingPipeline"]
        direction LR
        H["Hunters<br/>discover"] --> B["Brains<br/>p_true"] --> PE["PricingEngine<br/>Wang edge"] --> R["Risk / Budget<br/>size, drawdown,<br/>correlation, P&amp;L"]
    end

    STRAT["Strategies<br/>trading/strategies/<br/>model-free arbitrage<br/>(e.g. EventSumStrategy)"]

    WC --> PIPE
    WC --> STRAT

    PIPE --> EXEC["TradeExecutor"]
    STRAT --> EXEC
    EXEC --> DB[("SQLite<br/>data/{wallet_id}/trades.db")]

    classDef process fill:#cde2fb,stroke:#2a78d6,stroke-width:2px,color:#0b0b0b;
    classDef core fill:#ffe3cf,stroke:#eb6834,stroke-width:2px,color:#0b0b0b;
    classDef pipeline fill:#c9f0e1,stroke:#1baf7a,stroke-width:2px,color:#0b0b0b;
    classDef strat fill:#fbdbe7,stroke:#e87ba4,stroke-width:2px,color:#0b0b0b;
    classDef exec fill:#fde7c8,stroke:#eda100,stroke-width:2px,color:#0b0b0b;
    classDef db fill:#ece7fb,stroke:#4a3aa7,stroke-width:2px,color:#0b0b0b;

    class DASH,ENGINE process
    class WC core
    class H,B,PE,R pipeline
    class STRAT strat
    class EXEC exec
    class DB db
```

*Two OS processes (dashboard + engine) share state only through `trades.db` (WAL mode). Strategies run independently of the Hunters → Brains → PricingEngine → Risk/Budget pipeline — no anchor value or brain involved.*

**Core patterns used:**

| Pattern | Where |
|---|---|
| Template Method | `BaseBrain.evaluate()` orchestrates; subclasses override `_calculate_probability()` |
| Strategy | `BaseHunter` interface; `CryptoHunter` is the only hunter wired into the default `PolymarketScannerHunter` — `EconomyHunter` implements the same interface as a minimal example but isn't instantiated anywhere in production (see "Adding a topic" below). Also `trading/strategies/Strategy` for model-free arbitrage (`EventSumStrategy`) |
| Constructor DI | `WalletContext` bundles a wallet's config/state/db_path; most components take their dependencies through `__init__` rather than reading globals |
| Sequential Pipeline | Hunt → Evaluate (Brain + PricingEngine) → Risk-check → Execute in `SequentialTradingPipeline` |
| Factory | `get_brain_for_asset_type()` returns the right pricing model by asset class |

`DataBridge` is no longer a process-wide singleton — it's instantiated per wallet (`DataBridge(wallet_id=...)`) and reached through `WalletContext.bridge`. `core/bridge.py` keeps a `@st.cache_resource`-backed `get_bridge()` only as a backward-compatible singleton for the single-wallet dashboard.

---

## Project Structure

```
PolyBot/
│
├── brains/                     # Fair-value pricing models
│   ├── base.py                 # BaseBrain: entry-side Wang Transform → blend, EV, Kelly sizing
│   ├── crypto.py               # HybridCryptoBrain: Black-Scholes → raw probability
│   ├── economy.py              # EconomyBrain: normal distribution on macro indicators
│   └── pricing_engine.py       # PricingEngine: hierarchical Wang Transform (exit-side decay check only)
│
├── core/                       # Shared infrastructure
│   ├── models.py               # MarketData, TradeSignal, Position dataclasses
│   ├── trading_config.py       # TradingConfig: from_env() (config/.env) or from_file() (wallet config.json)
│   ├── bridge.py               # DataBridge: per-wallet live state (dashboard <-> engine)
│   ├── wallet_context.py       # WalletContext: bundles a wallet's config + bridge + db_path
│   ├── wallet_manager.py       # build_wallet_runtime(): wires one WalletContext's components (used by run_engine.py)
│   └── polymarket_client.py    # PolymarketClient: Gamma API + CLOB balance fetch (split out of hunters/scanner.py so the dashboard doesn't import ccxt/scipy)
│
├── hunters/                    # Market discovery and reference-data fetching
│   ├── base.py                 # BaseHunter interface + Polymarket pagination logic
│   ├── crypto.py               # CryptoHunter (CCXT anchor prices)
│   ├── economy.py              # EconomyHunter (FRED API)
│   ├── parsers.py              # Strike extraction utilities
│   └── clients/                # API clients (CCXT, FRED)
│       ├── ccxt_client.py      # CCXTDataClient: spot price, realized vol, funding rate, order book
│       └── fred.py
│
├── trading/                    # Execution pipeline and risk management
│   ├── decision_pipeline.py    # SequentialTradingPipeline + run_market_monitor()
│   ├── executor.py             # TradeExecutor: dry/paper/live order submission
│   ├── account.py              # Account: cash, equity, drawdown breaker, daily spend/trade limits, max-bet cap
│   ├── kelly.py                # Kelly bet-size formula
│   ├── risk_manager.py         # PortfolioManager: take-profit, stop-loss, drawdown circuit breaker
│   ├── correlation.py          # CorrelationTracker: category/symbol correlation between open positions
│   └── strategies/             # Constraint-based ("arbitrage") strategies — no brain/probability needed
│       ├── base.py             # Strategy interface, StrategySignal
│       └── event_sum.py        # EventSumStrategy: intra-event outcome-sum mispricing
│
├── store/                      # trades.db access shared by engine and dashboard
│   ├── writer.py               # Schema init, engine writes (events, status, positions, snapshots)
│   ├── reader.py               # Dashboard/CI queries and display shaping
│   └── db.py                   # Connection helper
│
├── ui/                         # Streamlit dashboard
│   ├── dashboard.py            # Main app: engine startup, layout, live refresh
│   └── components.py           # Equity curve, EV chart, correlation matrix, positions table
│
├── tests/
│   ├── unit/                   # Per-module unit tests
│   ├── integration/            # Multi-component integration tests
│   ├── e2e/                    # Full dry-run pipeline end-to-end tests
│   └── conftest.py             # Pytest fixtures
│
├── config/
│   ├── .env                    # Deployment credentials and runtime settings
│   ├── requirements.txt        # Runtime dependencies (installed in the image)
│   ├── requirements-dev.txt    # Runtime + test dependencies (local dev and CI)
│   └── Docker/
│       ├── Dockerfile
│       └── docker-compose.yml
│
├── .github/
│   └── workflows/
│       ├── deploy.yml          # Build → ECR push → EC2 deploy on push to main
│       └── claude.yml          # Claude Code bot for PR/issue automation
│
└── pytest.ini
```

---

## How It Works

### 1. Market Discovery (Hunters)

Each hunter queries the Polymarket Gamma API for open markets matching its asset class. It then fetches a real-world **anchor value** from an external source:

| Hunter | Markets | Anchor Source | Active by default? |
|---|---|---|---|
| `CryptoHunter` | BTC/ETH/SOL price markets | Spot price, realized vol, funding rate via CCXT (`CCXTDataClient`) | Yes — `PolymarketScannerHunter` defaults to `[CryptoHunter()]` |
| `EconomyHunter` | Fed Rate, CPI, GDP markets | FRED API | No — a minimal example; pass it explicitly via `PolymarketScannerHunter(hunters=[...])` |

**Adding a topic** takes two small classes and one registry line; `EconomyHunter` and `EconomyBrain` (about 260 lines together with `FredClient`) are the worked example:

1. A hunter in `hunters/` subclassing `BasePolymarketHunter`: `get_topic_type()`, `get_anchor_value()`, `get_live_truth()`, `extract_strike()`, `get_search_aliases()`.
2. A brain in `brains/` subclassing `BaseBrain`: implement `_calculate_probability()`; entry calibration, EV and Kelly sizing come from the base class.
3. One branch in `get_brain_for_asset_type()` (`brains/__init__.py`), then pass the hunter via `PolymarketScannerHunter(hunters=[...])`.

A separate, model-free path runs alongside the hunters: **strategies** (`trading/strategies/`) scan for arithmetic mispricings directly in market prices — no anchor value or brain involved. `EventSumStrategy` looks for multi-outcome events whose YES prices don't sum to $1.00.

### 2. Fair-Value Pricing (Brains + Entry-Side Calibration)

Each discovered market is passed to the matching `Brain`, which produces a **raw probability** the market resolves YES from the anchor value and a domain-specific statistical model:

- **Crypto**: routes per-market on resolution type (`classify_resolution_type` in `brains/crypto.py`, parsed from the market's own resolution-criteria text). Touch-resolving markets (any 1-minute candle crossing the strike before the deadline — currently 100% of live-traded crypto markets) use a first-passage/barrier probability formula; markets of unknown or expiry-only type fall back to the original Black-Scholes terminal-probability model (correct for that case). The touch-resolution router replaced a period where Black-Scholes terminal probability was used for all TTEs, which caused severe underconfidence specifically in the 10-50% predicted range the live strategy trades — see `docs/reports/PHASE1_FINDINGS.md`. Uses per-asset implied volatility (BTC 50%, ETH 70%, SOL 90%).
- **Economy**: Normal distribution around the current macro reading with historical volatility.

These raw models are often overconfident — near-certain probabilities on deep in-the-money markets that don't survive contact with the live market price. `BaseBrain.evaluate()` (`brains/base.py`) calibrates every raw probability against the market in a single step before computing EV:

**Market-anchored trust blend** (`ENTRY_K`, default `0.4`) — interpolates between the market price and the brain's raw probability in log-odds space: `post = sigmoid(logit(market) + ENTRY_K * (logit(brain) - logit(market)))`. `ENTRY_K` is a trust dial in `[0,1]`: `0` defers fully to the market (the brain is ignored), `1` trusts the brain fully, and in between trusts that fraction of the brain's divergence from the market. When the brain agrees with the market, `post == market` — so the model only moves the price when it genuinely disagrees, and never manufactures edge from nothing.

This is the third entry-side design, and each change fixed a concrete defect in the last:
- the original **Wang Transform** (`Φ(Φ⁻¹(p) + λ)`, `WANG_LAMBDA=-0.75`) had a crossover bug that pushed the real output range *away* from 0.5 (`docs/reports/PHASE1_FINDINGS.md`);
- a **shrink-toward-0.5 + separate market blend** fixed monotonicity but manufactured a spurious YES edge on cheap markets even when the brain agreed with the market — on a market priced 0.10 with the brain also at 0.10, it produced a +60% YES EV out of nothing (`docs/reports/A1_TRADE_RATE_FINDINGS.md`);
- the current **market-anchored** form eliminates that by anchoring on the market instead of 0.5.

The default `ENTRY_K=0.4` is a **conservative, market-leaning starting value**, not a fitted one: two analyses (`docs/reports/PHASE1_FINDINGS.md`, `docs/reports/A1_TRADE_RATE_FINDINGS.md`) found the brain's divergence from the market carries no usable signal yet in the traded range, so the model should only lightly influence price until forward dry-run data (`scripts/forward_calibration.py`) earns more trust. Raise it toward 1.0 only on that evidence.

`ENTRY_K=1.0` reproduces the brain's raw probability exactly (`PRICING_MODE=legacy` does the same at the pipeline level, for A/B comparison). `MODEL_WEIGHT` is **deprecated** — it is subsumed by `ENTRY_K` and no longer affects pricing; `from_env()` warns if it is still set.

This entry-side calibration is distinct from `PricingEngine`'s hierarchical Wang Transform (`WANG_BASE_LAMBDA`), which is used only on the **exit** side — see `trading/risk_manager.py`'s Wang-edge-decay check in Position Management below.

### 3. Trade Decision

The pipeline filters markets through several gates before executing:

1. Expected value (computed off the calibrated fair value above) must exceed `MIN_EV` (default `0.20`)
2. Time to expiry must be between `MIN_TTE_MINUTES` and `MAX_TTE_DAYS`
3. Daily spend must be below `DAILY_LIMIT_USD`
4. Available balance must exceed `MIN_TRADING_BALANCE`
5. New entries are paused while the wallet is in drawdown circuit-breaker pause (see below)
6. Position size is Kelly-criterion-scaled (`KELLY_FRACTION`, default quarter-Kelly), discounted by correlation exposure to already-open positions, and capped at `MAX_BET_SIZE_USD`

### 4. Position Management

Open positions are monitored each cycle. A position is closed when:
- PnL reaches `TAKE_PROFIT_PCT` (default +20%)
- PnL falls below `STOP_LOSS_PCT` (default -50%)
- EV (or Wang edge) drops below `MIN_HOLD_EV` (default -0.10) on re-evaluation

Separately, a **drawdown circuit breaker** tracks each wallet's peak equity: if current equity falls more than `MAX_DRAWDOWN_PCT` (default 20%) below that peak, new trade entries pause (existing positions still get managed/exited normally) until equity recovers.

### 5. Dashboard

The dashboard runs the trading engine in a background thread and auto-refreshes every 2 seconds via `st.fragment`. Three views:

- **Hunter** — live scan history table with EV coloring + terminal log feed
- **Portfolio** — open positions and EV distribution chart
- **Balance** — equity curve, win rate, and trade stats

---

## Arbitrage strategy — isolation status and gated entry points

Arbitrage (`EventSumStrategy` and its execution plumbing) is **not** isolated into its own module the way `CryptoHunter`/`EconomyHunter` live under `hunters/` — it's split across `trading/decision_pipeline.py`, `trading/executor.py`, and `trading/paper_venue.py`, interleaved with methods those files share with the crypto/model-driven path (`execute_trade`, `sell_position`, `_strategy_max_daily_trades`, `PaperVenue`'s market-order methods). A full extraction was assessed (~800 lines of genuinely arbitrage-specific code across three classes, none of it copy-paste — each piece calls back into shared state or shared executor/paper-adapter methods) and judged moderate-to-large, not worth the risk while arbitrage is simply parked rather than being actively developed. Instead, `ENABLE_ARBITRAGE` (default `True`) was audited as the single kill switch, confirmed as follows:

- **`EventSumStrategy(...)` is constructed in exactly one production call site** (`SequentialTradingPipeline.__init__`), and is never invoked unless scanned.
- **`_stage_strategy_scan()` is arbitrage's only production entry point**, called from exactly one place in the main loop (`run_forever()`). `if not self.config.enable_arbitrage: return` is its first line — before the `self.strategies` check, before the scan-interval throttle, before `PolymarketClient.get_multi_outcome_events()` (the Gamma API call), before any budget/cash reservation. When the flag is `False`: zero API calls, zero `strategy.scan()` calls, zero `STRATEGY-GROUP`/`STRATEGY-LEG`/`ARBITRAGE-FILL` log lines. Confirmed live via a 20-minute post-deploy log window with the flag off: 862 log rows, 0 arbitrage-related.
- **`_execute_strategy_group()`, `TradeExecutor.execute_arbitrage_group()`, and its three dispatch targets** (`_execute_live_arbitrage_group`, `_execute_paper_limit_arbitrage_group`, `_simulate_full_fill_arbitrage_group`) each have exactly one production caller, all reachable only through the gated path above (verified by a full-repo search for every call site).
- **`PaperVenue.place_limit_buy()`** (arbitrage's limit-order path) has exactly one caller, `_execute_paper_limit_arbitrage_group`, itself only reachable through the gate.
- **Background/cleanup tasks no longer touch arbitrage positions at all while the flag is off** — this used to be a "by design" exception (see history below) and no longer is: `paper.resolve_closed_markets()` (every 15 min) and `portfolio_manager.manage_portfolio()` (every loop tick — the source of the `STOP-LOSS`/`TAKE-PROFIT`/`EV-CONVERGENCE` log lines) both still run unconditionally in `run_forever()`, but each now has its own arbitrage-specific branch gated behind the flag:
  - `resolve_closed_markets(resolve_arbitrage=self.config.enable_arbitrage)` — when `False`, routes to `PaperVenue._resolve_non_arbitrage_closed_markets()`, which skips every market whose only tracked position came from `place_limit_buy()` (arbitrage's sole paper-fill path, tagged in `PaperVenue._arbitrage_tokens`) instead of calling `Engine.resolve_all()`. Crypto positions resolve exactly as before.
  - `manage_portfolio()` — resolves each position's `asset_type` (already-existing lookup, used elsewhere for correlation exposure) and skips the entire per-position exit/analytics block via `PortfolioManager._is_arbitrage_position()` when it starts with `"Arbitrage::"` and `enable_arbitrage` is `False`. Crypto positions in the same loop are handled exactly as before.
  
  Both changes are scoped to the arbitrage-tagged position only — the surrounding function still runs unconditionally for everything else in the book.
- **Shared state**: the Gate (`trading/gate.py`) is the one place both paths ask "already held?" (from the Ledger's open holdings, either side of a market) and "cooling down after an exit?"; the Account (`trading/account.py`) holds the one daily budget and trade counter both paths reserve against. Neither lets arbitrage create anything on the crypto path's behalf.

**Bottom line: with `ENABLE_ARBITRAGE=False`, there is no remaining code path — regardless of what positions exist in the account — where arbitrage-specific logic executes at all**, new trade or otherwise. Re-run this same search (`EventSumStrategy(`, `_execute_strategy_group(`, `execute_arbitrage_group(`, `_execute_live_arbitrage_group(`, `_execute_paper_limit_arbitrage_group(`, `_simulate_full_fill_arbitrage_group(`, `place_limit_buy(`, `resolve_closed_markets(`, `_is_arbitrage_position(`, `_arbitrage_tokens`) across the repo before trusting this note again if the code has changed since.

---

## Getting Started

### Prerequisites

- Python 3.11+
- A Polymarket account with a funded proxy wallet (for live trading)
- A FRED API key (only if you enable the economy example)

### Local Setup

```bash
# 1. Clone the repo
git clone https://github.com/your-org/polybot.git
cd polybot

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

# 3. Install dependencies
pip install -r config/requirements-dev.txt

# 4. Configure credentials
cp config/.env config/.env.local   # or edit config/.env directly
# Fill in POLYMARKET_PRIVATE_KEY and POLYMARKET_PROXY_ADDRESS
```

### Pre-commit Hooks

Install the git hooks once per clone (`pre-commit` comes with `config/requirements-dev.txt`):

```bash
pre-commit install
```

Every commit then runs four checks from `.pre-commit-config.yaml` and is rejected if any fails: leftover merge-conflict markers, files over 500 KB (so a local database like `trades.db` is never committed), private keys, and `ruff check` on the changed files. The ruff hook reads the same `ruff.toml` and ruff version as CI. Run them on every file with `pre-commit run --all-files`.

---

## Configuration

The dashboard supports two ways to configure a wallet:

1. **`config/.env`** (default, single-wallet) — process environment variables, loaded via `TradingConfig.from_env()`.
2. **A wallet `config.json`** — set `WALLET_CONFIG_PATH` to a JSON file (e.g. `data/wallet_alpha/config.json`) matching `TradingConfig`'s fields; loaded via `TradingConfig.from_file()`, isolated in its own `data/{wallet_id}/` directory with its own trade history. Both `ui/dashboard.py` and `run_engine.py` resolve config the same way (see `core/runtime_env.py`).

For the single-wallet `.env` path, copy the template and fill in your values:

```dotenv
# Polymarket wallet credentials (required)
POLYMARKET_PRIVATE_KEY=0x...
POLYMARKET_PROXY_ADDRESS=0x...
SIGNATURE_TYPE=2

# Trading mode (safe default — see Trading Modes section)
TRADING_MODE=dry_run

# Risk parameters
MIN_EV=0.20
DAILY_LIMIT_USD=5.0
MAX_BET_SIZE_USD=3.0
BANKROLL_USD=1000.0
MIN_TRADING_BALANCE=5.0

# Position exit thresholds
TAKE_PROFIT_PCT=0.20
STOP_LOSS_PCT=-0.50
MIN_HOLD_EV=-0.10

# Market filter
MIN_TTE_MINUTES=60
MAX_TTE_DAYS=180

# Entry-side calibration (see BaseBrain.evaluate() in brains/base.py):
# logit shrink -> market blending, applied to every brain's raw
# probability before EV is computed.
PRICING_MODE=wang            # "wang" or "legacy" (legacy = brain's raw probability, no calibration)
ENTRY_K=0.4                  # trust dial [0,1]; 0 = market only, 1 = brain only. Conservative default, not fitted - see docs/reports/A1_TRADE_RATE_FINDINGS.md
# MODEL_WEIGHT is deprecated (subsumed by ENTRY_K); remove it from your .env

# Exit-side pricing (see PricingEngine in brains/pricing_engine.py, used only
# by trading/risk_manager.py's Wang-edge-decay check on open positions)
WANG_BASE_LAMBDA=0.183
WANG_MIN_EDGE=0.05

# Risk management
KELLY_FRACTION=0.25           # quarter-Kelly
MAX_DRAWDOWN_PCT=0.20         # pause new entries past this equity drawdown

# External API key (optional — only for the economy example hunter)
FRED_API_KEY=...
```

---

## Running the Dashboard

```bash
# From the project root
streamlit run ui/dashboard.py
```

Opens at **http://localhost:8501**.

The dashboard will attempt to start the trading engine immediately on load. Ensure `config/.env` contains valid credentials before launching, or the app will show a startup error.

---

## Trading Modes

The bot supports two trading modes controlled by a single environment variable:

| `TRADING_MODE` | Behaviour |
|---|---|
| `dry_run` (default) | Simulates trades with virtual balance (`PAPER_BALANCE_USD`), real fee rates, full position tracking — no real orders submitted |
| `live_run` | Submits real orders to Polymarket CLOB with real funds. The engine refuses to start without a usable CLOB client (private key, proxy address, derivable API credentials) |

The sidebar toggle in the dashboard switches between Dry Run and Live Run at runtime without a restart. Switching to Live Run only takes effect if a CLOB client could be built at startup; otherwise the engine stays on paper.

> Start with `TRADING_MODE=dry_run` to observe and validate the engine's decisions before committing real funds.

---

## Running Tests

```bash
# Run all tests
pytest

# Run only unit tests
pytest tests/unit/

# Run with verbose output
pytest -v

# Run a specific test file
pytest tests/unit/test_brains_crypto.py
```

Test configuration is in `pytest.ini`. Async tests are handled automatically via `pytest-asyncio`.

---

## Deployment

The project ships with a Dockerfile and a GitHub Actions workflow for one-command deployment to AWS EC2.

### Docker (local)

```bash
docker compose -f config/Docker/docker-compose.yml up --build
```

Mounts `config/.env` for credentials and persists `trades.db` via a volume. Paper
trading state (the `pm_trader` engine's own SQLite DB plus the token→slug
mapping — see `trading/paper_venue.py`) lives in `./paper_trading/` and is
persisted the same way, so paper positions/balance survive a container restart.

### GitHub Actions (CI/CD)

Pushing to `main` triggers `.github/workflows/deploy.yml`. A push that changes
runtime code then goes through these jobs, each waiting for the one before:

1. `build`: builds the Docker image and pushes it to Amazon ECR (`eu-north-1`)
2. `deploy-staging`: replaces the Staging container (see below). If the EC2
   instance is stopped it deploys nothing and the rest of the run is skipped
   (green, not failed): the pipeline never starts the instance, since that
   would also bring Production's container back. Start it by hand, then
   re-run the workflow to deploy.
3. `verify-staging`: runs the meta-harness against Staging
4. `approve-production`: waits in the `production` environment for the 24-hour
   timer and the owner's Approve (see [Production gate](#production-gate))
5. `deploy-production`: checks Staging's trade history did not shrink, then
   replaces the Production container via AWS SSM
6. `meta-harness`: runs the meta-harness against Production

If any of them fails, the jobs after it are skipped (so a failing Staging check
stops Production) and the owner gets a failure email: GitHub's own "workflow
failed" notification, plus a Gmail email naming the failed job and check when
the `GMAIL_USERNAME` / `GMAIL_APP_PASSWORD` repo secrets are set (it is skipped
without them).

Runs are never cancelled as a whole. A newer runtime push supersedes an older
one only at the Production gate (see [Production gate](#production-gate)), and
a deploy that is already running is never cancelled: two Staging deploys, or
two Production deploys, run one after the other. A docs-only push cancels
nothing.

The image is tagged with the commit SHA and the container runs that SHA-tagged
image, so `docker ps` on the instance shows which commit is running.

The deploy step stops/removes the old container and prunes unused Docker images
(any image a container still uses is kept) before starting the new one, so
anything not explicitly volume-mounted is wiped
on every push. Two host paths are mounted into the container to survive that:
`/home/ec2-user/trades.db` → `/app/trades.db` and `/home/ec2-user/paper_trading`
→ `/app/paper_trading` (the latter holds the paper engine's positions/balance
and the token→slug map — losing it silently resets the paper equity curve and
orphans open paper positions on every deploy).

### Staging

Staging is a second container, `polybot-staging`, on the same EC2 instance as
Production. It runs the same SHA-tagged image Production will get, with:

- its dashboard on port **8502** (`http://<elastic IP>:8502`), open only to the
  owner's IP
- the env file `/home/ec2-user/.env.staging`, plus `DEPLOYMENT_ENV=staging`
  set by the deploy. With that marker the bot refuses to start in Live run
- no wallet key. The deploy refuses to run if the Staging env file sets one
- its own trade database and paper directory under `/home/ec2-user/staging/`,
  wiped on every Staging deploy. They are bind-mounted, so they survive a
  container restart within a run

The meta-harness runs against Staging without the "Trade history not wiped"
check, since Staging's history is wiped on purpose. Its dashboard check runs on
the instance itself, since port 8502 is closed to GitHub's runners.

**Owner's one-time manual steps** (the pipeline cannot do these):

1. In the EC2 security group, add an inbound rule for TCP port 8502 with your
   own IP as the source (`<your IP>/32`), not `0.0.0.0/0`.
2. On the instance, create `/home/ec2-user/.env.staging` with Dry run and no
   wallet key. Start from a copy of Production's `.env`, then remove
   `POLYMARKET_PRIVATE_KEY` / `POLYGON_PRIVATE_KEY` and set
   `TRADING_MODE=dry_run`:

   ```bash
   grep -vE '^(POLYMARKET_PRIVATE_KEY|POLYGON_PRIVATE_KEY|TRADING_MODE)=' \
     /home/ec2-user/.env > /home/ec2-user/.env.staging
   echo 'TRADING_MODE=dry_run' >> /home/ec2-user/.env.staging
   chmod 600 /home/ec2-user/.env.staging
   ```

### Production gate

`approve-production` runs in the GitHub environment `production`, which must be
set up (Settings > Environments > `production`) with:

- **Required reviewers**: the owner
- **Wait timer**: 1440 minutes (24 hours)
- **Allow administrators to bypass configured protection rules**: on

So Production deploys only after Staging passed its meta-harness, 24 hours have
passed, and the owner clicked Approve. `approve-production` is only the gate:
it runs no steps that touch AWS. `deploy-production` follows it, and its first
step fails the job (and emails, naming "Staging history did not shrink") if
Staging is no longer running this commit's image, if no Staging baseline was
recorded, or if Staging's `hunt_history` row count is below the baseline
`verify-staging` recorded. Production then runs the same SHA-tagged image
Staging ran.

**Superseding:** when a newer runtime push to `main` passes Staging and reaches
`approve-production`, it cancels the older run's pending approval (no email),
and the 24 hours restart with the newer commit. An approval already granted,
and a Production deploy already running, are not cancelled. If an older
approval is granted after the newer push replaced Staging but before it reached
the gate, `deploy-production`'s history check fails closed, because Staging no
longer runs the older commit.

**AWS OIDC:** the environment is on `approve-production`, not on the job that
assumes the AWS role, by design. A job with `environment: production` presents
the OIDC subject `repo:idanmuallem/PolyBot:environment:production` instead of
`repo:idanmuallem/PolyBot:ref:refs/heads/main`, so `deploy-production` keeps
the same subject as every other deploy job and the IAM role's trust policy
needs no change.

**Emergency path:** merge the fix to `main` as usual and let `build`,
`deploy-staging` and `verify-staging` pass. Staging is never skipped. When
`approve-production` is waiting, open the run and, as repo admin, use the
bypass option on the pending deployment to start it before the 24 hours are
up. The Staging history check and the Production meta-harness still run.

Required GitHub secrets: `AWS_ROLE_ARN`, ECR repository URL, EC2 instance ID.

---

## Environment Variables Reference

| Variable | Default | Description |
|---|---|---|
| `POLYMARKET_PRIVATE_KEY` | — | Private key for CLOB order signing |
| `POLYMARKET_PROXY_ADDRESS` | — | Proxy wallet address |
| `POLYGON_PRIVATE_KEY` | — | Alias for `POLYMARKET_PRIVATE_KEY` |
| `POLY_ADDRESS` | — | Alias for `POLYMARKET_PROXY_ADDRESS` |
| `SIGNATURE_TYPE` | `2` | Polymarket signature scheme (2 = proxy/funder) |
| `TRADING_MODE` | `dry_run` | Trading mode: `dry_run` (simulate) or `live_run` (real orders) |
| `PAPER_BALANCE_USD` | `1000.0` | Starting virtual balance for paper trading |
| `MIN_EV` | `0.20` | Minimum expected value (off the calibrated fair value) to enter a trade |
| `MIN_TTE_MINUTES` | `60` | Minimum time-to-expiry in minutes |
| `MAX_TTE_DAYS` | `180` | Maximum time-to-expiry in days |
| `DAILY_LIMIT_USD` | `5.0` | Maximum USD to spend per day |
| `MAX_BET_SIZE_USD` | `3.0` | Maximum single trade size in USD |
| `BANKROLL_USD` | `1000.0` | Total bankroll for Kelly sizing |
| `MIN_TRADING_BALANCE` | `5.0` | Minimum wallet balance to allow new trades |
| `TAKE_PROFIT_PCT` | `0.20` | Close position at +20% PnL |
| `STOP_LOSS_PCT` | `-0.50` | Close position at -50% PnL |
| `MIN_HOLD_EV` | `-0.10` | Close position if re-evaluated EV drops below this |
| `ENGINE_LOOP_DELAY` | `2.0` | Seconds between scan cycles |
| `TRADES_DB_PATH` | `/app/trades.db` | SQLite database path (single-wallet mode). Also derives the paper trading data directory as `<parent of this path>/paper_trading` (e.g. `/app/paper_trading`) — must line up with whatever host directory is volume-mounted to that container path, or paper positions/balance/token map won't survive a redeploy |
| `WALLET_CONFIG_PATH` | — | Path to a wallet `config.json`; if set, overrides `.env`-based config for that wallet |
| `PRICING_MODE` | `wang` | `wang` (calibrated fair value) or `legacy` (brain's raw probability, no calibration) |
| `ENTRY_K` | `0.4` | Entry-side trust dial (`BaseBrain.evaluate()`), `[0,1]`; `0` = defer to market, `1` = trust brain fully. Market-anchored interpolation; conservative default, not fitted — see `docs/reports/A1_TRADE_RATE_FINDINGS.md` |
| `MODEL_WEIGHT` | _(deprecated)_ | Subsumed by `ENTRY_K` under the market-anchored design; no longer affects pricing. `from_env()` warns if set. |
| `WANG_BASE_LAMBDA` | `0.183` | Exit-side hierarchical Wang Transform base risk-premium (`PricingEngine`, position-decay check only) |
| `WANG_MIN_EDGE` | `0.05` | Minimum \|Wang edge\| (probability points) for the exit-side decay check |
| `KELLY_FRACTION` | `0.25` | Fraction of full Kelly used for position sizing |
| `MAX_DRAWDOWN_PCT` | `0.20` | Equity drop from peak that pauses new entries (exits still run) |
| `ENABLE_ARBITRAGE` | `True` | Top-level kill switch for the arbitrage strategy path (EventSumStrategy). `False` skips it entirely at the top of the scan cycle — no Gamma event-discovery calls, no `strategy.scan()`, no `STRATEGY-GROUP`/`STRATEGY-LEG` logs — and also stops the periodic resolve-check and portfolio manager from touching any already-open arbitrage position (see "Arbitrage strategy — isolation status and gated entry points" below). Not the same as `ARBITRAGE_MAX_DAILY_TRADES=0`, which still scans/evaluates every cycle and only rejects at the budget gate |
| `ARBITRAGE_DAILY_LIMIT_USD` | `50.0` | Daily USD budget reserved for the arbitrage strategy path — independent of `CRYPTO_DAILY_LIMIT_USD`, so one path can't starve the other's spend on the shared wallet balance |
| `ARBITRAGE_MAX_DAILY_TRADES` | `50` | Daily trade-count cap for the arbitrage strategy path |
| `CRYPTO_DAILY_LIMIT_USD` | `50.0` | Daily USD budget reserved for the crypto/model-driven strategy path |
| `CRYPTO_MAX_DAILY_TRADES` | `50` | Daily trade-count cap for the crypto/model-driven strategy path |
| `ARBITRAGE_ORDER_TIMEOUT_SECONDS` | `60` | Seconds to wait for each arbitrage leg's limit order to fill before cancelling the whole group |
| `ARBITRAGE_CRYPTO_FIRST` | `True` | Scan crypto event groups before general ones, so crypto gets first claim on the arbitrage budget |
| `FRED_API_KEY` | — | Only takes effect if `EconomyHunter` is wired into `PolymarketScannerHunter`'s `hunters=` list — not active in the default deployment (see "Market Discovery" above) |
