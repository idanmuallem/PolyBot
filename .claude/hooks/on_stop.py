"""Claude Code Stop hook: run ruff and pytest before Claude may finish.

Exit 0 lets Claude stop. Exit 2 sends the output on stderr back to Claude.
Any other exit code is treated as a broken hook and does NOT block.

After MAX_ATTEMPTS failed attempts in one turn, Claude is allowed to stop and
the user sees a warning, so an unfixable failure cannot loop forever.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


MAX_ATTEMPTS = 3


def read_input() -> dict:
    """Return the JSON that Claude Code sends on stdin, or {} if there is none."""
    if sys.stdin.isatty():
        return {}
    try:
        return json.load(sys.stdin)
    except ValueError:
        return {}


def main() -> int:
    data = read_input()
    # One small counter file per session, outside the repo
    counter = Path(tempfile.gettempdir()) / f"claude_stop_{data.get('session_id', 'manual')}.count"
    # A false flag means a new turn, so start counting again
    if not data.get("stop_hook_active"):
        counter.unlink(missing_ok=True)

    root = Path(os.environ.get("CLAUDE_PROJECT_DIR", Path(__file__).resolve().parents[2]))
    venv = root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python = str(venv) if venv.exists() else sys.executable

    # Skip the checks when no Python file differs from origin/main (e.g. a question-only turn).
    changed = ""
    for cmd in (["git", "diff", "--name-only", "origin/main"],
                ["git", "ls-files", "--others", "--exclude-standard"]):
        result = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
        if result.returncode != 0:
            changed = "unknown.py"  # cannot tell, so run the checks
            break
        changed += result.stdout
    if not any(line.endswith(".py") for line in changed.splitlines()):
        return 0

    for check in (["ruff", "check", "."], ["pytest", "-q"]):
        result = subprocess.run([python, "-m", *check], cwd=root, capture_output=True,
                                text=True, encoding="utf-8", errors="replace")
        if result.returncode != 0:
            # Only the tail, so a long failure does not flood the context
            output = (result.stdout + result.stderr)[-4000:]
            message = f"{' '.join(check)} failed:\n{output}"
            attempts = int(counter.read_text()) if counter.exists() else 0
            if attempts >= MAX_ATTEMPTS:
                warning = (f"WARNING: {' '.join(check)} still fails after "
                           f"{MAX_ATTEMPTS} attempts. The task is NOT done.")
                print(json.dumps({"systemMessage": warning}))
                return 0
            counter.write_text(str(attempts + 1))
            sys.stderr.buffer.write(message.encode("utf-8", errors="replace"))
            return 2
    counter.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
