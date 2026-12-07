"""Check that a packaged VibeScribe build starts and quits cleanly.

Usage: python scripts/smoke_test.py PATH_TO_EXECUTABLE

Runs the app with VIBESCRIBE_SMOKE_TEST set, so it opens its window and quits
itself after a few seconds, using a throwaway data folder. Then checks the exit
code and the app's log. Used by CI on the Windows and macOS builds.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

TIMEOUT_SECONDS = 120


def data_dir_env(root: Path) -> tuple[dict[str, str], Path]:
    """Environment that points the app's data folder into ``root``, and its log path."""
    if sys.platform == "win32":
        return {"APPDATA": str(root)}, root / "VibeScribe" / "vibescribe.log"
    if sys.platform == "darwin":
        log = root / "Library" / "Application Support" / "VibeScribe" / "vibescribe.log"
        return {"HOME": str(root)}, log
    return {"XDG_CONFIG_HOME": str(root)}, root / "vibescribe" / "vibescribe.log"


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    exe = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        overrides, log_path = data_dir_env(Path(tmp))
        env = {**os.environ, **overrides, "VIBESCRIBE_SMOKE_TEST": "1"}
        try:
            code = subprocess.run([str(exe)], env=env, timeout=TIMEOUT_SECONDS).returncode
        except subprocess.TimeoutExpired:
            print(f"FAIL: still running after {TIMEOUT_SECONDS}s")
            return 1
        log = log_path.read_text(encoding="utf-8") if log_path.exists() else ""

    print(log or "(no log written)")
    problems = []
    if code != 0:
        problems.append(f"exit code {code}")
    if "VibeScribe exited" not in log:
        problems.append("the log doesn't show a clean exit")
    starts = log.count("Starting VibeScribe")
    if starts > 1:
        problems.append(f"the app started {starts} times (a child process relaunched it)")
    problems += [f"logged an error: {line}" for line in log.splitlines() if " ERROR " in line]
    for problem in problems:
        print(f"FAIL: {problem}")
    if not problems:
        print("OK: the app started and quit cleanly")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
