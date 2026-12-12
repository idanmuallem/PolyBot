# PolyBot

## Project

PolyBot is an autonomous quantitative trading bot for Polymarket crypto markets, built and operated solo. Pricing: Black-Scholes (first-passage for touch-resolving markets) calibrated by a market-anchored blend (`ENTRY_K`); the Wang Transform survives only on the exit side (`brains/pricing_engine.py`). Goal: validate in Dry run before risking real capital. Vocabulary: @GLOSSARY.md.

## Current state (update often)

- Trading mode is the single env var `TRADING_MODE=dry_run|live_run` (`core/trading_config.py`). Keep it one enum; boolean flag pairs stay out.
- The EC2 dry-run is STOPPED (AWS budget). The bot and its deploy pipeline stay off until I say otherwise. Never trigger deploys, touch AWS resources, or modify the EC2 `.env`. On `main` the pipeline never starts a stopped instance (`config/ci/check_ec2_running.sh`): a runtime push skips Staging and everything after it.
- Staging exists on `main` (not on older branches): a second container on the same instance, always Dry run, no wallet key, history wiped every deploy (`DEPLOYMENT_ENV=staging`, `config/ci/deploy_staging.sh`).
- Arbitrage is disabled in the deployed env via `ENABLE_ARBITRAGE=false`. The code default is `True` (`core/trading_config.py`), so a missing env var enables it. Keep it off.
- Only the crypto strategy is active (`PolymarketScannerHunter` defaults to `[CryptoHunter()]`). `EconomyHunter`/`EconomyBrain` (FRED) stay as a minimal, never-instantiated example of adding a topic: a `BasePolymarketHunter` subclass, a `BaseBrain` subclass, one branch in `get_brain_for_asset_type()`.

## Architecture map

Flow: `CryptoHunter` (`hunters/`) -> [Arbitrage Hunter = `trading/strategies/event_sum.py`, disabled] -> Brain (`brains/`: `crypto.py` raw p, `base.py` entry calibration) -> `TradeExecutor` (`trading/executor.py`) -> `PortfolioManager` (`trading/risk_manager.py`: take-profit, stop-loss, Wang-edge decay).

- `run_engine.py`: headless engine process. `ui/dashboard.py`: Streamlit process. They share state only through `trades.db` in WAL mode (`store/writer.py`, `store/reader.py`). No IPC. `config/Docker/entrypoint.sh` starts both; a crashed engine stays dead until the container restarts, by design.
- `trading/decision_pipeline.py`: `SequentialTradingPipeline` (hunt, evaluate, risk-check, execute). It builds `Account` (cash, drawdown breaker, daily budget) and shares one `Gate` (`trading/gate.py`) with the portfolio manager.
- `trading/venue.py` defines the `Venue` protocol; `paper_venue.py` (Dry run), `clob_venue.py` (Live run), `fake_venue.py` (tests). `trading/ledger.py` records trades and positions.
- `core/wallet_context.py`: `WalletContext` bundles one wallet's config, `DataBridge`, `db_path` and runtime components. `core/wallet_manager.py:build_wallet_runtime()` wires them. Components take dependencies through `__init__`; add no module-level globals or singletons.
- Two clocks. Day clock: `SequentialTradingPipeline(clock=...)` is injectable and drives `Account.daily_reset` (UTC budget day) and Ledger timestamps. Cooldown clock: `Gate` calls `datetime.now(timezone.utc)` directly for the post-exit cooldown, so tests cannot move it. Inject any new time logic through the pipeline clock.
- `core/runtime_env.py`: config resolution shared by engine and dashboard. `core/models.py`: dataclasses and `PRICE_FLOOR`/`PRICE_CEILING`.
- `config/ci/`: post-deploy check scripts. `scripts/`: analysis and backtests. `scripts/loop/`: agentic-loop helpers. `docs/reports/`: findings.

## Commands

Python 3.12 (CI and Docker); local venv is `.venv`. Install with `pip install -r config/requirements-dev.txt`.

- Engine: `python run_engine.py`
- Dashboard: `streamlit run ui/dashboard.py`
- Full suite: `pytest` (`pytest.ini` sets `testpaths = tests`, asyncio auto)
- One test: `pytest tests/unit/test_kelly.py::test_name`
- Lint: `ruff check .` (`ruff.toml`; lint only, no formatter)
- Layout: `tests/unit`, `tests/integration`, `tests/e2e`; harnesses in `tests/tick_harness.py` and `tests/venue_harness.py`.
- Deploy (`.github/workflows/deploy.yml` on `main`): `test` (ruff, then pytest) runs on every push and PR. A push to `main` that touches runtime files (not only `docs/`, `scripts/`, `tests/`, `*.md`) runs `build` (OIDC role, ECR image tagged with the commit SHA), `deploy-staging`, `verify-staging` (meta-harness), `approve-production` (the `production` environment: my approval plus a 24-hour wait), `deploy-production`, then the Production `meta-harness`. `notify-failure` emails on any failed job.

## Hard rules

- Dry-run parity: Dry run mirrors Live run exactly. Differences live only as Venue properties (`trading/venue.py`, `tests/unit/test_venue_contract.py`). Any other divergence is a bug.
- When `entry_k` or other entry-side logic changes, wipe all dry-run data (`trades.db` and `paper_trading/`) and restart the agent, so the dataset never mixes regimes. Remind me whenever a change triggers this.
- Skip pole markets: enter only when `PRICE_FLOOR` <= price <= `PRICE_CEILING` (`core/models.py`, 0.30 and 0.80). No longshot or low-payoff entries.
- Deploy verification confirms execution, not queuing: poll `aws ssm get-command-invocation` after `send-command`. A failed validation fails the job and emails; it triggers no automatic rollback.
- Place no real-money orders. Never read, print or edit secrets or `.env` files.
- Prefer minimal infrastructure and fewer abstractions. Weigh every addition against its overhead for a one-person operation.

## Polymarket API gotchas

Only what the repo confirms:

- Positions are queried by the proxy wallet address (`user={proxy_address}`, `trading/clob_venue.py`), never by display name.
- Gamma `/events` paginates with `limit=100` and `offset` (`hunters/base.py`).
- Data API `/trades` has no time-range filter, only offset pagination, newest first; deep history needs offset search (`scripts/backtest_crypto_brain.py`).
- `PolymarketClient` and `hunters/base.py` hold the Gamma calls; `clob_venue.py` holds the CLOB and Data API calls. Check those before adding another endpoint.

## Known defects (do not silently "fix" these)

- `ENTRY_K=0.4` is a conservative placeholder, not a fitted value. Raise it only on forward dry-run evidence (`scripts/forward_calibration.py`, `docs/reports/A1_TRADE_RATE_FINDINGS.md`).
- Crypto markets whose resolution text is not recognized as touch-style, and TTE under 1 day, still use terminal Black-Scholes (`brains/crypto.py`). The fallback is deliberate.

## Workflow

- Implement on a branch and push it. I open the PR, review it and merge it myself. Never merge and never push to main: push only to the feature branch, never to `main` (and never commit on it).
- Done means: the full `pytest` suite exits 0, `ruff check .` reports no new errors, and the diff stays limited to the task. Headless and autonomous runs stop on exactly this condition.
- Write code comments, commit messages and notes in English.

## Rejected approaches

- Kalshi cross-venue arbitrage: spread windows last seconds and capital would split across platforms.
- ClickHouse: DuckDB is the analytics choice.

## Agent skills

### Issue tracker

Issues are tracked in GitHub Issues on idanmuallem/PolyBot (via the `gh` CLI). See @docs/agents/issue-tracker.md.

### Triage labels

Uses the five default triage labels (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See @docs/agents/triage-labels.md.

### Domain docs

Single-context: one root @GLOSSARY.md plus `docs/adr/`. See @docs/agents/domain.md.
