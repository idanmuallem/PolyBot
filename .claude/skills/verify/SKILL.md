---
name: verify
description: Run PolyBot locally in Dry run and check that a change really works. Use after changing runtime code, before saying it is done.
---

# Verify a change

Tests passing is not enough. Run the code you changed and show what happened.

## Safety
- Never read or edit `.env` files. The app loads `config/.env` by itself.
- Set all three variables below before every run. `DEPLOYMENT_ENV=staging` makes startup refuse Live run.
- Never touch the dashboard's "Live Trading" toggle.

## Setup
Check which system you are on first.

Cloud session (Linux): packages and variables are already set up. Confirm with `echo $DEPLOYMENT_ENV $TRADING_MODE`, and stop if it is not `staging dry_run`.

Windows (PowerShell), with `.venv` active:

    pip install -r config/requirements-dev.txt
    $env:DEPLOYMENT_ENV="staging"; $env:TRADING_MODE="dry_run"; $env:TRADES_DB_PATH="scratch/trades.db"

## Run
- Engine: `python run_engine.py`. It loops forever, so run it in the background, watch the output for about a minute, then stop it.
- Dashboard: `python -m streamlit run ui/dashboard.py --server.address=localhost`

## Check
1. Exercise the part you changed. If a live market cannot trigger it, use `tests/tick_harness.py` or `tests/venue_harness.py`.
2. Try one case that should be rejected, such as a price outside `PRICE_FLOOR` to `PRICE_CEILING`.
3. Show the relevant output lines. For a dashboard change, show a screenshot.
4. Say what you could not verify.

Delete `scratch/` when you finish.
