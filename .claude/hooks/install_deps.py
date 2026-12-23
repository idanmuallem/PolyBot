"""Claude Code SessionStart hook: install the project packages in cloud sessions only."""
import os
import subprocess
import sys
from pathlib import Path


def main() -> int:
    if os.environ.get("CLAUDE_CODE_REMOTE") != "true":
        return 0  # leave the local machine alone
    root = Path(__file__).resolve().parents[2]
    return subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-r", "config/requirements-dev.txt"],
        cwd=root,
    ).returncode


if __name__ == "__main__":
    sys.exit(main())
