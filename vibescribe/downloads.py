"""Optional add-ons downloaded on request: pinned wheels, checked and unpacked into the data folder.

A ``Pack`` is a set of wheels from PyPI, each pinned by version and SHA-256
hash, and the files to take out of them. It's downloaded only when the user
agrees to it, into ``<data folder>/<pack.name>/<pack.version>/``, and used
offline from then on. Nothing here knows what the files are for: the NVIDIA
GPU libraries (``cuda_libs``) are one pack, and whisper.cpp for the Apple
Silicon GPU (``apple_gpu``) another. ``download_file`` fetches a single
pinned file the same way, such as a model.

The folder appears only when it's complete. Files are unpacked into a
temporary folder next to it, which is renamed into place at the end, so a
download that stops partway (no network, disk full, app closed) never leaves
something that looks usable.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import tempfile
import threading
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from vibescribe.paths import app_data_dir

log = logging.getLogger(__name__)

# (bytes so far, bytes in all)
ProgressCallback = Callable[[int, int], None]

CHUNK = 1 << 20
TIMEOUT = 30  # seconds without data before a download gives up
# Temporary folders start with this; anything left from a stopped download is deleted.
PARTIAL_PREFIX = ".partial-"
# In a pack's folder: delete its copies at the next start (they were in use).
REMOVE_MARKER = ".remove"


class DownloadError(RuntimeError):
    """A download failed; the message says why, for Settings."""


class DownloadCancelled(DownloadError):
    def __init__(self) -> None:
        super().__init__("The download was cancelled.")


@dataclass(frozen=True)
class Wheel:
    """One pinned file to download: a wheel on PyPI, or a model file."""

    url: str
    sha256: str
    size: int  # bytes

    @property
    def filename(self) -> str:
        return PurePosixPath(self.url).name


@dataclass(frozen=True)
class Pack:
    """Pinned wheels, and the files to unpack from them."""

    name: str  # its folder in the data folder, such as "cuda"
    version: str  # the folder inside that; a new pin is a new folder
    label: str  # for messages: "NVIDIA's GPU libraries"
    wheels: tuple[Wheel, ...]
    # Where a file in a wheel goes, relative to the pack's folder; None skips it.
    place: Callable[[str], str | None]
    # Files the unpacked folder must have, or the download counts as failed.
    required: tuple[str, ...] = ()
    # Where to keep it; None means the data folder. Tests point it elsewhere.
    base: Path | None = field(default=None, compare=False)

    @property
    def download_size(self) -> int:
        return sum(w.size for w in self.wheels)

    @property
    def root(self) -> Path:
        return (self.base or app_data_dir()) / self.name

    @property
    def folder(self) -> Path:
        return self.root / self.version


def is_complete(pack: Pack, folder: Path) -> bool:
    return folder.is_dir() and all((folder / name).is_file() for name in pack.required)


def installed(pack: Pack) -> Path | None:
    """The pack's folder if it was downloaded for this version and not removed since."""
    if (pack.root / REMOVE_MARKER).exists():
        return None
    return pack.folder if is_complete(pack, pack.folder) else None


def download(
    pack: Pack,
    on_progress: ProgressCallback | None = None,
    cancel: threading.Event | None = None,
    opener: Callable = urllib.request.urlopen,
) -> Path:
    """Download, check and unpack ``pack``; returns its folder. Raises DownloadError.

    Runs for minutes: call it off the UI thread. Setting ``cancel`` stops it
    at the next chunk, leaving nothing behind.
    """
    tidy(pack)
    if is_complete(pack, pack.folder):
        # Removed this session but still in use, so it couldn't be deleted yet.
        (pack.root / REMOVE_MARKER).unlink(missing_ok=True)
        return pack.folder
    try:
        pack.root.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=PARTIAL_PREFIX, dir=pack.root))
    except OSError as exc:
        raise DownloadError(f"Couldn't save {pack.label}: {exc}") from exc
    try:
        files = staging / "files"
        files.mkdir()
        done, total = 0, pack.download_size
        for wheel in pack.wheels:
            archive = staging / wheel.filename

            def progress(got: int, before: int = done) -> None:
                if on_progress is not None:
                    on_progress(before + got, total)

            _fetch(pack.label, wheel, archive, progress, cancel, opener)
            _unpack(pack, archive, files)
            archive.unlink()
            done += wheel.size
        missing = [name for name in pack.required if not (files / name).is_file()]
        if missing:
            raise DownloadError(f"{pack.label} were missing {', '.join(missing)}.")
        if pack.folder.exists():
            shutil.rmtree(pack.folder)
        files.rename(pack.folder)
    except DownloadError:
        raise
    except OSError as exc:
        raise DownloadError(f"Couldn't save {pack.label}: {exc}") from exc
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    (pack.root / REMOVE_MARKER).unlink(missing_ok=True)
    tidy(pack)  # versions pinned before this one
    log.info("Downloaded %s into %s", pack.label, pack.folder)
    return pack.folder


def download_file(
    file: Wheel,
    target: Path,
    label: str,
    on_progress: ProgressCallback | None = None,
    cancel: threading.Event | None = None,
    opener: Callable = urllib.request.urlopen,
) -> Path:
    """Download one pinned file (not a wheel) to ``target``, checked; returns ``target``.

    Like a pack, it appears only when complete: it's downloaded next to
    ``target`` under a temporary name, then renamed. A temporary file an
    earlier download left (the app quit partway) is deleted first, so call
    this for one file at a time per folder. Raises DownloadError.
    """
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        remove_partial_files(target.parent)
        fd, name = tempfile.mkstemp(prefix=PARTIAL_PREFIX, dir=target.parent)
        os.close(fd)
    except OSError as exc:
        raise DownloadError(f"Couldn't save {label}: {exc}") from exc
    partial = Path(name)
    try:

        def progress(got: int) -> None:
            if on_progress is not None:
                on_progress(got, file.size)

        _fetch(label, file, partial, progress, cancel, opener)
        os.replace(partial, target)
    except OSError as exc:
        raise DownloadError(f"Couldn't save {label}: {exc}") from exc
    finally:
        partial.unlink(missing_ok=True)
    log.info("Downloaded %s into %s", label, target)
    return target


def remove_partial_files(folder: Path) -> int:
    """Delete what downloads that stopped partway left in ``folder``. Returns the bytes freed.

    Only ``download_file``'s temporary files, never a finished one.
    """
    freed = 0
    if not folder.is_dir():
        return 0
    for path in folder.glob(f"{PARTIAL_PREFIX}*"):
        try:
            if path.is_file():
                size = path.stat().st_size
                path.unlink()
                freed += size
        except OSError:
            log.debug("Couldn't delete %s", path, exc_info=True)
    if freed:
        log.info("Deleted %d bytes of stopped downloads in %s", freed, folder)
    return freed


def _fetch(
    label: str,
    wheel: Wheel,
    target: Path,
    on_progress: Callable[[int], None],
    cancel: threading.Event | None,
    opener: Callable,
) -> None:
    """Download one file to ``target``, checking its size and hash."""
    digest = hashlib.sha256()
    got = 0
    log.info("Downloading %s", wheel.url)
    try:
        request = urllib.request.Request(wheel.url, headers={"User-Agent": "VibeScribe"})
        with opener(request, timeout=TIMEOUT) as response, target.open("wb") as out:
            while chunk := response.read(CHUNK):
                if cancel is not None and cancel.is_set():
                    raise DownloadCancelled()
                out.write(chunk)
                digest.update(chunk)
                got += len(chunk)
                if got > wheel.size:
                    break
                on_progress(got)
    except DownloadError:
        raise
    except OSError as exc:
        if isinstance(exc, urllib.error.URLError | TimeoutError | ConnectionError):
            raise DownloadError(
                f"Couldn't download {label}. Check the internet connection. ({exc})"
            ) from exc
        raise DownloadError(f"Couldn't save {label}: {exc}") from exc
    if got != wheel.size or digest.hexdigest() != wheel.sha256:
        log.warning(
            "%s: got %d bytes with SHA-256 %s, expected %d and %s",
            wheel.filename,
            got,
            digest.hexdigest(),
            wheel.size,
            wheel.sha256,
        )
        raise DownloadError(
            f"The download of {label} was incomplete or damaged, so it wasn't used. "
            "Try again later."
        )


def _unpack(pack: Pack, archive: Path, folder: Path) -> None:
    try:
        with zipfile.ZipFile(archive) as wheel:
            for member in wheel.infolist():
                if member.is_dir():
                    continue
                place = pack.place(member.filename)
                if place is None:
                    continue
                target = folder / place
                # Only ever inside ``folder``, whatever the wheel says.
                if not target.resolve().is_relative_to(folder.resolve()):
                    raise DownloadError(f"{pack.label} had an unexpected file: {place}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with wheel.open(member) as src, target.open("wb") as out:
                    shutil.copyfileobj(src, out, CHUNK)
    except zipfile.BadZipFile as exc:
        raise DownloadError(f"The download of {pack.label} was damaged. ({exc})") from exc


def remove(pack: Pack) -> bool:
    """Delete every downloaded copy of ``pack``. Only its own folder is touched.

    Returns False if some files are in use (DLLs this run has loaded): the
    copy is no longer used, and it's deleted at the next start.
    """
    if not pack.root.exists():
        return True
    (pack.root / REMOVE_MARKER).touch()
    if _clear(pack.root):
        return True
    log.info("%s are in use; they'll be deleted at the next start", pack.label)
    return False


def _clear(root: Path) -> bool:
    """Delete ``root``, keeping its removal marker for as long as anything else is left.

    Whether it's all gone. The marker is never deleted with files that
    couldn't be, which would make a removed copy look usable again.
    """
    for entry in root.iterdir():
        if entry.name == REMOVE_MARKER:
            continue
        try:
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)
            else:
                entry.unlink()
        except OSError:
            pass
    if any(entry.name != REMOVE_MARKER for entry in root.iterdir()):
        return False
    shutil.rmtree(root, ignore_errors=True)
    return not root.exists()


def tidy(pack: Pack) -> None:
    """Finish a removal from an earlier run, and delete stopped downloads and old versions.

    Leaves the current version alone unless it was removed.
    """
    root = pack.root
    if not root.is_dir():
        return
    if (root / REMOVE_MARKER).exists():
        _clear(root)
        return
    for entry in root.iterdir():
        if entry.is_dir() and entry.name != pack.version:
            shutil.rmtree(entry, ignore_errors=True)


def folder_place(pattern: str, names: tuple[str, ...]) -> Callable[[str], str | None]:
    """A ``Pack.place`` that takes the files named ``names`` from wheel folders matching
    ``pattern`` (such as ``nvidia/*/bin``), and puts them side by side."""

    def place(member: str) -> str | None:
        path = PurePosixPath(member)
        if path.name in names and path.parent.match(pattern):
            return path.name
        return None

    return place
