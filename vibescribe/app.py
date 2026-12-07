"""Entry point: logging, DPI awareness, settings, and the Tk main loop."""

from __future__ import annotations

import logging
import os
import sys
import tkinter as tk
from logging.handlers import RotatingFileHandler
from pathlib import Path

from vibescribe import __version__
from vibescribe import settings as settings_store
from vibescribe.paths import app_data_dir, store_python_data_dirs

log = logging.getLogger("vibescribe")

# CI sets this to check that a packaged build starts: the app opens its window,
# runs the event loop for a few seconds, then quits normally.
SMOKE_TEST_ENV = "VIBESCRIBE_SMOKE_TEST"


def _setup_logging() -> Path:
    log_path = app_data_dir() / "vibescribe.log"
    handlers: list[logging.Handler] = [
        RotatingFileHandler(log_path, maxBytes=1_000_000, backupCount=2, encoding="utf-8")
    ]
    if sys.stderr is not None:  # None under pythonw and the packaged app
        handlers.append(logging.StreamHandler())
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
    )
    return log_path


def _enable_dpi_awareness() -> None:
    """Without this, Windows bitmap-scales the window and it looks blurry."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        log.debug("Could not enable DPI awareness", exc_info=True)


def _legacy_settings_paths() -> tuple[Path, ...]:
    """Where versions before 0.2 kept settings.json (the working directory)."""
    # Data a Microsoft Store Python run left in its redirected folder.
    candidates = [d / "settings.json" for d in store_python_data_dirs()]
    candidates.append(Path.cwd() / "settings.json")
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).parent / "settings.json")
    else:
        candidates.append(Path(__file__).resolve().parent.parent / "settings.json")
    return tuple(candidates)


def main() -> None:
    log_path = _setup_logging()
    log.info("Starting VibeScribe %s (log: %s)", __version__, log_path)
    _enable_dpi_awareness()

    settings = settings_store.load(legacy_paths=_legacy_settings_paths())

    root = tk.Tk()
    scale = max(1.0, root.winfo_fpixels("1i") / 96.0)
    if sys.platform == "darwin":
        # Tk on macOS treats a point as one screen pixel, so the font sizes,
        # chosen for Windows' 96 dpi, would come out about 25% small.
        root.tk.call("tk", "scaling", 96 / 72)

    from vibescribe.ui.main_window import MainWindow

    def report_callback_exception(exc, value, tb) -> None:  # noqa: ANN001
        log.error("Unhandled UI error", exc_info=(exc, value, tb))

    root.report_callback_exception = report_callback_exception
    try:
        window = MainWindow(root, settings, scale=scale)
        if os.environ.get(SMOKE_TEST_ENV):
            log.info("Smoke test: quitting in 5 seconds")
            root.after(5000, window.quit)
        root.mainloop()
    except Exception:
        log.exception("VibeScribe crashed")
        raise
    finally:
        log.info("VibeScribe exited")


if __name__ == "__main__":
    main()
