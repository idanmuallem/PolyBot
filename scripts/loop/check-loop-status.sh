#!/usr/bin/env bash
# check-loop-status.sh — one-glance status of the last agentic-loop.sh run.
# Run from the repo root. Safe to run anytime, including mid-run.

set -uo pipefail

echo "=== Lock ==="
if [[ -f .agentic-loop.lock ]] && flock -n -x .agentic-loop.lock -c true 2>/dev/null; then
  echo "Not running (lock is free)."
elif [[ -f .agentic-loop.lock ]]; then
  echo "Still running (lock held)."
else
  echo "Never started (no lock file yet)."
fi

echo
echo "=== Last 15 lines of loop.log ==="
[[ -f loop.log ]] && tail -n 15 loop.log || echo "No loop.log yet."

echo
echo "=== Exit condition markers ==="
if grep -q "Exit condition met" loop.log 2>/dev/null; then
  echo "✅ DONE — tests passed and agent signaled LOOP_DONE. Check for a pushed loop/* branch."
  git branch --list 'loop/*' 2>/dev/null
elif grep -q "Hit MAX_ITERS" loop.log 2>/dev/null; then
  echo "⚠️  STOPPED — ran out of iterations without meeting the exit condition. Needs human review."
elif grep -q "invocation failed or timed out" loop.log 2>/dev/null; then
  echo "❌ FAILED — a claude -p call errored or timed out."
else
  echo "In progress or not yet run."
fi

echo
echo "=== Current branch / dirty state ==="
git branch --show-current 2>/dev/null
git status --short 2>/dev/null | head -20

echo
echo "=== scripts/loop/PROGRESS.md tail ==="
[[ -f scripts/loop/PROGRESS.md ]] && tail -n 30 scripts/loop/PROGRESS.md || echo "No scripts/loop/PROGRESS.md yet."
