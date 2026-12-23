# PolyBot
 
## Project
 
PolyBot is an autonomous quantitative trading bot for Polymarket crypto markets, built and operated solo. Pricing: Black-Scholes (first-passage for touch-resolving markets) calibrated by a market-anchored blend (`ENTRY_K`, `market_anchored_shrink` in `brains/pricing_engine.py`). Goal: validate in Dry run before risking real capital. Vocabulary: @GLOSSARY.md.
 
## Current state (update often)
 
- Trading mode is the single env var `TRADING_MODE=dry_run|live_run` (`core/trading_config.py`). Keep it one enum; boolean flag pairs stay out.
- The EC2 dry-run is STOPPED (AWS budget). The bot and its deploy pipeline stay off until I say otherwise. Never trigger deploys, touch AWS resources, or modify the EC2 `.env`. On `main` the pipeline never starts a stopped instance (`config/ci/check_ec2_running.sh`): a runtime push skips Staging and everything after it.
- Staging exists on `main` (not on older branches): a second container on the same instance, always Dry run, no wallet key, history wiped every deploy (`DEPLOYMENT_ENV=staging`, `config/ci/deploy_staging.sh`).
- Only the crypto strategy is active (`PolymarketScannerHunter` defaults to `[CryptoHunter()]`). `EconomyHunter`/`EconomyBrain` (FRED) stay as a minimal, never-instantiated example of adding a topic: a `BasePolymarketHunter` subclass, a `BaseBrain` subclass, one branch in `get_brain_for_asset_type()`.
 
## Design constraints
 
- The engine (`run_engine.py`) and dashboard (`ui/dashboard.py`) are separate processes that share state only through `trades.db` (WAL mode). No IPC.
- A crashed engine stays dead until the container restarts, by design.
- Components take dependencies through `__init__`; add no module-level globals or singletons.
- Inject new time logic through the `SequentialTradingPipeline` clock, so tests can move it.
 
## Commands
 
Python 3.12 (CI and Docker); local venv is `.venv`. Install with `pip install -r config/requirements-dev.txt`.
 
- Engine: `python run_engine.py`
- Dashboard: `streamlit run ui/dashboard.py`
- Full suite: `pytest` (`pytest.ini` sets `testpaths = tests`, asyncio auto)
- One test: `pytest tests/unit/test_account_budget.py::test_reserve_approves_the_stake`
- Lint: `ruff check .` (`ruff.toml`; lint only, no formatter)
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
- `hunters/base.py` holds the Gamma calls; `clob_venue.py` holds the CLOB and Data API calls. Check those before adding another endpoint.
 
## Known defects (do not silently "fix" these)
 
- `ENTRY_K=0.4` is a conservative placeholder, not a fitted value. Raise it only on forward dry-run evidence (`scripts/forward_calibration.py`, `scripts/trade_rate_check.py`).
- Crypto markets whose resolution text is not recognized as touch-style, and TTE under 1 day, still use terminal Black-Scholes (`brains/crypto.py`). The fallback is deliberate.
 
## Workflow
 
- Implement on a feature branch and push only that branch. I open the PR, review it and merge it, so never commit on, push to or merge into `main`: a runtime change there starts the deploy pipeline.
- Done means: the full `pytest` suite exits 0, `ruff check .` reports no new errors, and the diff stays limited to the task. Headless and autonomous runs stop on exactly this condition.
- Write code comments, commit messages and notes in English.
 
## Rejected approaches
 
- Kalshi cross-venue arbitrage: spread windows last seconds and capital would split across platforms.
- ClickHouse: DuckDB is the analytics choice.
 
## Agent skills
 
- Issues are in GitHub Issues on idanmuallem/PolyBot (`gh` CLI): read `docs/agents/issue-tracker.md` before working with them.
- Triage labels: `docs/agents/triage-labels.md`.
- Domain docs and ADRs: `docs/agents/domain.md`.
 