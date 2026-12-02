#!/usr/bin/env bash
#
# prep-before-loop.sh — clears the dirty working tree per the pickup plan,
# so agentic-loop.sh's own dirty-tree check has something clean to start
# from. Run this once, from the PolyBot repo root, before the loop.
#
# What it does, in order:
#   1. Shows you the diff for the pre-existing modified files (the
#      first-passage brain fix + router) and asks you to confirm before
#      committing them — these are real finished work, not noise, but you
#      should look once before they land.
#   2. Commits the four new Phase 1 artifacts as their own separate commit.
#   3. Refuses to continue if anything else is still dirty afterward.

set -euo pipefail

BRAIN_FILES=(
  "brains/crypto.py"
  "core/models.py"
  "hunters/base.py"
  "tests/unit/test_brains_crypto.py"
  "trading/decision_pipeline.py"
)

PHASE1_FILES=(
  "scripts/backtest_crypto_brain.py"
  "scripts/phase1_analysis.py"
  "data/backtest_resolved_markets.csv"
  "docs/reports/PHASE1_FINDINGS.md"
)

if [[ ! -d .git ]]; then
  echo "Run this from the PolyBot repo root (no .git found here)." >&2
  exit 1
fi

echo "=== Step 1: pre-existing modified files (likely the first-passage brain fix) ==="
any_brain_changed=false
for f in "${BRAIN_FILES[@]}"; do
  if ! git diff --quiet -- "$f" 2>/dev/null; then
    any_brain_changed=true
  fi
done

if $any_brain_changed; then
  git diff -- "${BRAIN_FILES[@]}"
  echo
  read -r -p "Commit the files above as 'Fix crypto brain to use first-passage probability formula'? [y/N] " ans
  if [[ "$ans" == "y" || "$ans" == "Y" ]]; then
    git add -- "${BRAIN_FILES[@]}"
    git commit -m "Fix crypto brain to use first-passage probability formula

Replaces terminal Black-Scholes with a first-passage/barrier formula for
touch-resolving markets, plus a resolution-type router. Validated by
backtest: Brier ~0.047 vs market ~0.057 (was ~0.17 under the old formula).

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>"
    echo "Committed."
  else
    echo "Skipped — resolve these yourself (commit or stash) before running the loop."
  fi
else
  echo "No pending changes in those files — nothing to do here."
fi

echo
echo "=== Step 2: Phase 1 artifacts ==="
existing=()
for f in "${PHASE1_FILES[@]}"; do
  [[ -e "$f" ]] && existing+=("$f")
done

if [[ ${#existing[@]} -gt 0 ]]; then
  git add -- "${existing[@]}"
  if ! git diff --cached --quiet; then
    git commit -m "Add Phase 1 backtest + calibration analysis for Wang transform redesign

Rebuilds the historical backtest (56 resolved BTC/ETH markets, 164
snapshots) and analyzes whether brain-market divergence predicts
correctness. Finding: no significant signal (r=-0.103, p=0.189 for
magnitude; direction signal confounded by 94% NO-outcome sample). See
docs/reports/PHASE1_FINDINGS.md.

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>"
    echo "Committed."
  else
    echo "Already committed — nothing to do."
  fi
else
  echo "No Phase 1 artifact files found at expected paths — check you're in the right repo."
fi

echo
echo "=== Step 3: final check ==="
if [[ -n "$(git status --porcelain)" ]]; then
  echo "Working tree is still dirty:" >&2
  git status --short >&2
  echo "Resolve this before running agentic-loop.sh — it will refuse to start otherwise." >&2
  exit 1
fi

echo "Working tree is clean. Ready to run agentic-loop.sh."
