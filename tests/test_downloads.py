"""Downloading pinned wheels into the data folder (vibescribe.downloads), with stand-in wheels."""

import hashlib
import io
import threading
import urllib.error
import zipfile
from pathlib import Path

import pytest

from vibescribe import downloads
from vibescribe.downloads import DownloadCancelled, DownloadError, Pack, Wheel

REQUIRED = ("cublas64_12.dll", "cublasLt64_12.dll")


def make_wheel(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buffer.getvalue()


GOOD = make_wheel(
    {
        "nvidia/cublas/bin/cublas64_12.dll": b"cublas",
        "nvidia/cublas/bin/cublasLt64_12.dll": b"cublasLt",
        "nvidia/cublas/bin/nvblas64_12.dll": b"not needed",
        "nvidia/cublas/include/cublas.h": b"not needed",
        "nvidia_cublas_cu12-1.dist-info/METADATA": b"not needed",
    }
)


def wheel_for(data: bytes, name: str = "stand_in-1-py3-none-win_amd64.whl") -> Wheel:
    return Wheel(
        url=f"https://example.invalid/{name}",
        sha256=hashlib.sha256(data).hexdigest(),
        size=len(data),
    )


def pack_for(tmp_path, *wheels: Wheel, version: str = "v1") -> Pack:
    return Pack(
        name="cuda",
        version=version,
        label="the stand-in libraries",
        wheels=wheels,
        place=downloads.folder_place("nvidia/*/bin", REQUIRED),
        required=REQUIRED,
        base=tmp_path,
    )


class Server:
    """Serves wheels by URL instead of the network; can fail partway."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files
        self.fail_after: int | None = None  # bytes, then a network error
        self.requests = []

    def __call__(self, request, timeout):
        self.requests.append(request.full_url)
        if request.full_url not in self.files:
            raise urllib.error.URLError("no route to host")
        return _Response(self.files[request.full_url], self.fail_after)


class _Response(io.BytesIO):
    def __init__(self, data: bytes, fail_after: int | None) -> None:
        super().__init__(data)
        self.fail_after = fail_after

    def read(self, size=-1):
        if self.fail_after is not None and self.tell() >= self.fail_after:
            raise TimeoutError("the read operation timed out")
        return super().read(min(size, 7))  # small chunks, so progress is reported


def leftovers(pack: Pack) -> list[str]:
    return sorted(p.name for p in pack.root.iterdir()) if pack.root.exists() else []


def test_downloads_checks_and_unpacks_only_the_named_files(tmp_path):
    wheel = wheel_for(GOOD)
    pack = pack_for(tmp_path, wheel)
    progress = []
    assert downloads.installed(pack) is None
    folder = downloads.download(
        pack, lambda done, total: progress.append((done, total)), None, Server({wheel.url: GOOD})
    )
    assert folder == tmp_path / "cuda" / "v1"
    assert sorted(p.name for p in folder.iterdir()) == sorted(REQUIRED)
    assert (folder / "cublasLt64_12.dll").read_bytes() == b"cublasLt"
    assert downloads.installed(pack) == folder
    assert leftovers(pack) == ["v1"]  # no temporary folder or wheel left
    assert progress[-1] == (len(GOOD), len(GOOD))
    assert [done for done, _ in progress] == sorted(done for done, _ in progress)


def test_progress_counts_every_wheel(tmp_path):
    first = make_wheel({"nvidia/cublas/bin/cublas64_12.dll": b"a"})
    second = make_wheel({"nvidia/cublas/bin/cublasLt64_12.dll": b"b"})
    wheels = (wheel_for(first, "a.whl"), wheel_for(second, "b.whl"))
    pack = pack_for(tmp_path, *wheels)
    progress = []
    server = Server({wheels[0].url: first, wheels[1].url: second})
    downloads.download(pack, lambda done, total: progress.append(done), None, server)
    assert progress[-1] == len(first) + len(second) == pack.download_size
    assert downloads.installed(pack) is not None


def test_a_bad_hash_leaves_nothing(tmp_path):
    wheel = wheel_for(GOOD)
    tampered = GOOD[:-1] + bytes([GOOD[-1] ^ 1])
    pack = pack_for(tmp_path, wheel)
    with pytest.raises(DownloadError, match="incomplete or damaged"):
        downloads.download(pack, None, None, Server({wheel.url: tampered}))
    assert downloads.installed(pack) is None
    assert leftovers(pack) == []


def test_an_interrupted_download_leaves_nothing(tmp_path):
    wheel = wheel_for(GOOD)
    pack = pack_for(tmp_path, wheel)
    server = Server({wheel.url: GOOD})
    server.fail_after = len(GOOD) // 2
    with pytest.raises(DownloadError, match="Check the internet connection"):
        downloads.download(pack, None, None, server)
    assert leftovers(pack) == []
    # And it can be tried again.
    server.fail_after = None
    assert downloads.download(pack, None, None, server) == pack.folder


def test_no_network(tmp_path):
    pack = pack_for(tmp_path, wheel_for(GOOD))
    with pytest.raises(DownloadError, match="Check the internet connection"):
        downloads.download(pack, None, None, Server({}))
    assert downloads.installed(pack) is None


def test_a_wheel_without_the_required_files_fails(tmp_path):
    data = make_wheel({"nvidia/cublas/bin/cublas64_12.dll": b"only one"})
    wheel = wheel_for(data)
    pack = pack_for(tmp_path, wheel)
    with pytest.raises(DownloadError, match="missing cublasLt64_12.dll"):
        downloads.download(pack, None, None, Server({wheel.url: data}))
    assert leftovers(pack) == []


def test_cancelling_leaves_nothing(tmp_path):
    wheel = wheel_for(GOOD)
    pack = pack_for(tmp_path, wheel)
    cancel = threading.Event()

    def progress(done, total):
        if done > 20:
            cancel.set()

    with pytest.raises(DownloadCancelled):
        downloads.download(pack, progress, cancel, Server({wheel.url: GOOD}))
    assert leftovers(pack) == []


def test_a_stopped_download_from_an_earlier_run_is_ignored_and_tidied(tmp_path):
    wheel = wheel_for(GOOD)
    pack = pack_for(tmp_path, wheel)
    partial = pack.root / f"{downloads.PARTIAL_PREFIX}abc" / "files"
    partial.mkdir(parents=True)
    (partial / "cublas64_12.dll").write_bytes(b"half")
    assert downloads.installed(pack) is None
    downloads.tidy(pack)
    assert leftovers(pack) == []


def test_an_old_version_is_not_used_and_is_deleted_after_the_new_one(tmp_path):
    wheel = wheel_for(GOOD)
    old = pack_for(tmp_path, wheel, version="v0")
    downloads.download(old, None, None, Server({wheel.url: GOOD}))
    new = pack_for(tmp_path, wheel, version="v1")
    assert downloads.installed(new) is None
    downloads.download(new, None, None, Server({wheel.url: GOOD}))
    assert leftovers(new) == ["v1"]


def test_remove_deletes_only_the_pack(tmp_path):
    wheel = wheel_for(GOOD)
    pack = pack_for(tmp_path, wheel)
    downloads.download(pack, None, None, Server({wheel.url: GOOD}))
    (tmp_path / "models").mkdir()
    (tmp_path / "settings.json").write_text("{}")
    assert downloads.remove(pack) is True
    assert not pack.root.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["models", "settings.json"]
    assert downloads.remove(pack) is True  # nothing to remove


def test_remove_while_in_use_hides_it_until_the_next_start(tmp_path, monkeypatch):
    wheel = wheel_for(GOOD)
    pack = pack_for(tmp_path, wheel)
    server = Server({wheel.url: GOOD})
    downloads.download(pack, None, None, server)
    # Windows can't delete a DLL that's loaded: rmtree deletes everything else.
    rmtree = downloads.shutil.rmtree

    def rmtree_with_locked_dlls(path, ignore_errors=False):
        for file in sorted(Path(path).rglob("*"), reverse=True):
            if file.is_file() and file.name not in REQUIRED:
                file.unlink()
            elif file.is_dir() and not any(file.iterdir()):
                file.rmdir()
        if not any(Path(path).iterdir()):
            Path(path).rmdir()

    monkeypatch.setattr(downloads.shutil, "rmtree", rmtree_with_locked_dlls)
    assert downloads.remove(pack) is False
    assert downloads.installed(pack) is None
    downloads.tidy(pack)  # as at a start while they're still locked somehow
    assert downloads.installed(pack) is None
    # Turned on again in the same run: the copy is still whole, so it's used as it is.
    assert downloads.download(pack, None, None, server) == pack.folder
    assert downloads.installed(pack) == pack.folder
    assert len(server.requests) == 1
    # Removed again, and at the next start the files can be deleted.
    assert downloads.remove(pack) is False
    assert downloads.installed(pack) is None
    monkeypatch.setattr(downloads.shutil, "rmtree", rmtree)
    downloads.tidy(pack)
    assert not pack.root.exists()


def test_tidy_finishes_a_removal(tmp_path):
    wheel = wheel_for(GOOD)
    pack = pack_for(tmp_path, wheel)
    downloads.download(pack, None, None, Server({wheel.url: GOOD}))
    (pack.root / downloads.REMOVE_MARKER).touch()
    downloads.tidy(pack)
    assert not pack.root.exists()


def test_unpacked_files_stay_inside_the_folder(tmp_path):
    data = make_wheel({"evil.dll": b"x", **{f"nvidia/cublas/bin/{n}": b"ok" for n in REQUIRED}})
    wheel = wheel_for(data)
    pack = Pack(
        name="cuda",
        version="v1",
        label="the stand-in libraries",
        wheels=(wheel,),
        place=lambda member: "../evil.dll" if member == "evil.dll" else None,
        base=tmp_path,
    )
    with pytest.raises(DownloadError, match="unexpected file"):
        downloads.download(pack, None, None, Server({wheel.url: data}))
    assert not (tmp_path / "cuda" / "evil.dll").exists()
    assert leftovers(pack) == []


def test_folder_place():
    place = downloads.folder_place("nvidia/*/bin", REQUIRED)
    assert place("nvidia/cublas/bin/cublas64_12.dll") == "cublas64_12.dll"
    assert place("nvidia/cublas/bin/nvblas64_12.dll") is None
    assert place("nvidia/cublas/lib/cublas64_12.dll") is None
    assert place("cublas64_12.dll") is None


# --- one file (a model) ----------------------------------------------------------


def test_download_file_checks_it_and_puts_it_in_place(tmp_path):
    data = b"model weights" * 50
    file = wheel_for(data, "ggml-base.bin")
    target = tmp_path / "models" / "ggml-base.bin"
    progress = []
    server = Server({file.url: data})
    got = downloads.download_file(
        file, target, "the base model", lambda d, t: progress.append((d, t)), None, server
    )
    assert got == target
    assert target.read_bytes() == data
    assert progress[-1] == (len(data), len(data))
    assert sorted(p.name for p in target.parent.iterdir()) == ["ggml-base.bin"]


@pytest.mark.parametrize("problem", ["damaged", "interrupted", "no network"])
def test_a_failed_file_download_leaves_nothing(tmp_path, problem):
    data = b"model weights" * 50
    file = wheel_for(data, "ggml-base.bin")
    target = tmp_path / "models" / "ggml-base.bin"
    server = Server({file.url: data[:-1] + b"X" if problem == "damaged" else data})
    if problem == "interrupted":
        server.fail_after = len(data) // 2
    if problem == "no network":
        server.files = {}
    with pytest.raises(DownloadError, match="the base model"):
        downloads.download_file(file, target, "the base model", None, None, server)
    assert list(target.parent.iterdir()) == []


def test_cancelling_a_file_download_leaves_nothing(tmp_path):
    data = b"model weights" * 50
    file = wheel_for(data, "ggml-base.bin")
    target = tmp_path / "ggml-base.bin"
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(DownloadCancelled):
        server = Server({file.url: data})
        downloads.download_file(file, target, "the base model", None, cancel, server)
    assert list(tmp_path.iterdir()) == []


def test_a_file_download_stopped_by_quitting_is_deleted_next_time(tmp_path):
    # The app quit mid-download: its daemon thread never reached the clean-up.
    folder = tmp_path / "models"
    folder.mkdir()
    stopped = folder / f"{downloads.PARTIAL_PREFIX}abc123"
    stopped.write_bytes(b"x" * 500)
    finished = folder / "ggml-small.bin"
    finished.write_bytes(b"keep")
    data = b"model weights" * 50
    file = wheel_for(data, "ggml-base.bin")
    server = Server({file.url: data})
    downloads.download_file(file, folder / "ggml-base.bin", "the base model", None, None, server)
    assert sorted(p.name for p in folder.iterdir()) == ["ggml-base.bin", "ggml-small.bin"]


def test_remove_partial_files(tmp_path):
    (tmp_path / f"{downloads.PARTIAL_PREFIX}1").write_bytes(b"x" * 10)
    (tmp_path / f"{downloads.PARTIAL_PREFIX}2").write_bytes(b"x" * 5)
    (tmp_path / "ggml-base.bin").write_bytes(b"keep")
    assert downloads.remove_partial_files(tmp_path) == 15
    assert [p.name for p in tmp_path.iterdir()] == ["ggml-base.bin"]
    assert downloads.remove_partial_files(tmp_path / "missing") == 0
