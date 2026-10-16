"""Launcher kept for `python vibescribe.py` / `uv run vibescribe.py` and PyInstaller.

Equivalent to `python -m vibescribe`.
"""

from vibescribe.app import main

if __name__ == "__main__":
    main()
