#!/usr/bin/env bash
#
# agentic-loop.sh — autonomous engineering loop for Claude Code
#
# Anatomy mapping:
#   Trigger    -> however you invoke this script (manual, cron, git hook, CI job)
#   Sub-agent  -> the `claude -p` call below (swap in a second adversarial
#                 `claude -p` call as a reviewer if you want two roles)
#   Plugins    -> whatever tools Claude Code already has permission to use
#                 (git, pytest, gh, etc.) — configure via auto mode / allowedTools
#   State      -> scripts/loop/PROGRESS.md, read (windowed) and appended to each iteration
#   Exit cond. -> tests pass AND the agent emits LOOP_DONE, OR MAX_ITERS hit
#
# Usage:
#   1. Write scripts/loop/TASK.md with the goal and what "done" means.
#   2. Run this from the repo root: bash scripts/loop/agentic-loop.sh
#   3. Walk away. Check scripts/loop/PROGRESS.md and loop.log when you're back.
#
# Requires: claude CLI configured for non-interactive use (auto mode enabled,
# or an explicit --allowedTools list) so it never blocks on a permission
# prompt with nobody there to answer it. Requires `jq`, `git`, `flock`.
#
# NOTE (Windows): this is a bash script. Run it under WSL or Git Bash —
# it will not run directly in PowerShell/cmd.

set -euo pipefail

TASK_FILE="${1:-scripts/loop/TASK.md}"
MAX_ITERS="${MAX_ITERS:-8}"
TEST_CMD="${TEST_CMD:-pytest -q}"
CLAUDE_TIMEOUT="${CLAUDE_TIMEOUT:-1800}"     # seconds; kill a hung claude -p call
PROGRESS_WINDOW="${PROGRESS_WINDOW:-3}"      # how many recent iterations to feed back into the prompt
# Tools the agent may use without a permission prompt. Nobody is there to
# answer one in an unattended run, so anything not listed here silently
# stalls the whole loop until CLAUDE_TIMEOUT kills it. Deliberately excludes
# network/deploy/trading tools (WebFetch, gh, git push, aws, ssh) — this repo
# is a live trading bot, and the loop's own git push at the end is the only
# network action it should ever take.
ALLOWED_TOOLS="${ALLOWED_TOOLS:-Read,Write,Edit,Bash(pytest*),Bash(python*),Bash(git diff*),Bash(git status*),Bash(git add*),Bash(git log*),Bash(grep*),Bash(rg*),Bash(find*)}"
LOG="loop.log"
STATE="scripts/loop/PROGRESS.md"
LOCK_FILE=".agentic-loop.lock"
BASE_BRANCH="$(git branch --show-current)"
LOOP_BRANCH="${LOOP_BRANCH:-loop/$(date +%Y%m%d-%H%M%S)}"

log() { echo "$1" | tee -a "$LOG"; }

# Phone notification via ntfy.sh — no signup, just install the ntfy app
# (Android/iOS) and subscribe to your topic. Set NTFY_TOPIC as a secret/env
# var; pick something unguessable since ntfy topics are public by name.
notify() {
  [[ -z "${NTFY_TOPIC:-}" ]] && return 0
  curl -s -d "$1" "https://ntfy.sh/${NTFY_TOPIC}" >/dev/null 2>&1 || true
}

# --- preflight ---------------------------------------------------------

for bin in claude jq git flock; do
  command -v "$bin" >/dev/null 2>&1 || { echo "Missing required tool: $bin" >&2; exit 1; }
done

if [[ ! -f "$TASK_FILE" ]]; then
  echo "No $TASK_FILE found. Write the goal + exit criteria there first." >&2
  exit 1
fi

exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "Another agentic-loop.sh run holds the lock ($LOCK_FILE). Exiting." >&2
  exit 1
fi

if [[ -n "$(git status --porcelain)" ]]; then
  echo "Working tree is dirty. Commit or stash before starting an autonomous run." >&2
  exit 1
fi

# Never run loose on main/master — always work on a dedicated branch so a
# bad run can be thrown away with a single branch delete.
if [[ "$BASE_BRANCH" == "main" || "$BASE_BRANCH" == "master" ]]; then
  git checkout -b "$LOOP_BRANCH"
  log "Created and switched to $LOOP_BRANCH (off $BASE_BRANCH)"
else
  LOOP_BRANCH="$BASE_BRANCH"
  log "Running on existing branch $LOOP_BRANCH"
fi

touch "$STATE"
iter=0
total_cost=0
notify "🚀 agentic-loop started on $LOOP_BRANCH (max $MAX_ITERS iterations)"

log "=== Baseline test run — $(date -Iseconds) ==="
if $TEST_CMD > "test_output_iter0.log" 2>&1; then
  log "Baseline: tests pass before any changes."
else
  log "Baseline: tests already failing before any changes (see test_output_iter0.log)."
fi

# --- main loop -----------------------------------------------------------

while (( iter < MAX_ITERS )); do
  iter=$((iter + 1))
  log "=== Iteration $iter/$MAX_ITERS — $(date -Iseconds) ==="

  # Only feed the last PROGRESS_WINDOW "## Iteration" sections back into the
  # prompt — PROGRESS.md itself keeps the full history on disk.
  RECENT_PROGRESS=$(awk -v n="$PROGRESS_WINDOW" '
    /^## Iteration/{c++} {b[c]=b[c] $0 "\n"}
    END{for(i=(c-n+1<1?1:c-n+1);i<=c;i++) printf "%s", b[i]}
  ' "$STATE")

  PROMPT=$(cat <<EOF
You are working autonomously on this task. Nobody is watching this session
in real time, so do not ask questions — make a reasonable assumption, note
it in $STATE, and keep going.

TASK:
$(cat "$TASK_FILE")

RECENT PROGRESS (last $PROGRESS_WINDOW iterations; full history is in $STATE
on disk if you need to grep it):
$RECENT_PROGRESS

Rules:
- Make real code changes, don't just describe them.
- Run the test suite yourself before you claim anything is fixed.
- Append a "## Iteration $iter" section to $STATE: what you changed, why,
  and the result of running the tests.
- Only if the task is fully complete and the full test suite passes, end
  your final message with the exact line: LOOP_DONE
EOF
)

  RESULT_JSON=$(timeout "$CLAUDE_TIMEOUT" claude -p "$PROMPT" --output-format json --max-turns 40 --allowedTools "$ALLOWED_TOOLS" 2>>"$LOG") || {
    log "Claude Code invocation failed or timed out — stopping for human review."
    notify "❌ agentic-loop failed on iteration $iter (invocation error/timeout) — $LOOP_BRANCH"
    exit 3
  }

  echo "$RESULT_JSON" | jq -r '.result' | tee -a "$LOG"

  cost=$(echo "$RESULT_JSON" | jq -r '.cost_usd // 0')
  turns=$(echo "$RESULT_JSON" | jq -r '.num_turns // "?"')
  duration_ms=$(echo "$RESULT_JSON" | jq -r '.duration_ms // "?"')
  total_cost=$(awk -v a="$total_cost" -v b="$cost" 'BEGIN{printf "%.4f", a+b}')
  log "Iteration $iter: turns=$turns duration_ms=$duration_ms cost_usd=$cost running_total_usd=$total_cost"

  # External verification — never trust the agent's self-report alone.
  # This is what makes the exit condition "verifiable" rather than "claimed".
  if $TEST_CMD > "test_output_iter${iter}.log" 2>&1; then
    tests_pass=true
  else
    tests_pass=false
  fi

  agent_claims_done=false
  if echo "$RESULT_JSON" | jq -r '.result' | grep -q "LOOP_DONE"; then
    agent_claims_done=true
  fi

  if $tests_pass && $agent_claims_done; then
    log "Exit condition met: tests pass and agent signaled done. Total cost: \$${total_cost}"
    git add -A
    git commit -m "Loop: $(head -n 1 "$TASK_FILE") (iteration $iter)"
    # Push the dedicated loop branch, not main — let your existing CI/CD
    # (tests -> deploy -> AWS) take it from there via a normal PR.
    git push -u origin "$LOOP_BRANCH"
    notify "✅ agentic-loop DONE after $iter iteration(s), \$${total_cost} — $LOOP_BRANCH pushed"
    exit 0
  fi

  if ! $tests_pass; then
    log "Tests still failing — feeding the failure back into the next iteration."
    {
      echo "## Iteration $iter — test failures"
      tail -n 40 "test_output_iter${iter}.log"
    } >> "$STATE"
  fi
done

log "Hit MAX_ITERS ($MAX_ITERS) without meeting the exit condition. Total cost: \$${total_cost}. Stopping for human review."
exit 2
