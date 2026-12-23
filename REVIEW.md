# Review instructions

Failure in this repo means losing money or leaking the wallet key. A change that can
place a real order unintentionally, bypass a risk limit or expose a secret is always Important.

- A claim about behavior needs a file and a line as evidence.
- If a bug is part of a pattern, say so, so every case gets fixed.
- Dry run must mirror Live run. A difference outside the Venue properties is a bug.
- When entry-side pricing changes (`ENTRY_K`, the brains), say that dry-run data must be wiped.
- When `trading/` changes, check for SQLite thread errors, phantom sells, incomplete baskets and double-buys after a restart.
- When persisted state changes, check that it survives a redeploy (mounted paths only).
- Skip generated files and anything `ruff` or CI already checks.
- Style and naming are a Nit. Report five of those at most.
