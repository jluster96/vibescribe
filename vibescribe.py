"""Launcher kept for `python vibescribe.py` / `uv run vibescribe.py` and PyInstaller.

Equivalent to `python -m vibescribe`.
"""

import multiprocessing

from vibescribe.app import main

if __name__ == "__main__":
    # In the packaged app, a child process (such as the resource tracker macOS
    # starts when the model download creates a lock) re-runs this executable.
    # Without this call, each one would open another VibeScribe.
    multiprocessing.freeze_support()
    main()
