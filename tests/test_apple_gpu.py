"""Finding whisper.cpp for the Apple Silicon GPU (vibescribe.apple_gpu), with stand-in folders."""

import dataclasses
import hashlib
import io
import sys
import zipfile

import pytest

from vibescribe import apple_gpu, downloads


@pytest.fixture
def mac(monkeypatch, tmp_path):
    """An Apple Silicon Mac, whatever runs this, with the pack kept in ``tmp_path``."""
    monkeypatch.setattr(apple_gpu.sys, "platform", "darwin")
    monkeypatch.setattr(apple_gpu.platform, "machine", lambda: "arm64")
    pack = dataclasses.replace(apple_gpu.pack_for((3, 13)), base=tmp_path / "data")
    monkeypatch.setattr(apple_gpu, "PACK", pack)
    monkeypatch.setattr(apple_gpu, "_added", None)
    monkeypatch.setattr(sys, "path", list(sys.path))  # put back afterwards
    return pack


def put_pack(pack):
    for name in pack.required:
        path = pack.folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"stand-in")


@pytest.mark.parametrize(
    ("platform", "machine", "supported"),
    [
        ("darwin", "arm64", True),
        ("darwin", "x86_64", False),  # an Intel Mac, or Python under Rosetta
        ("win32", "AMD64", False),
        ("linux", "aarch64", False),
    ],
)
def test_supported_only_on_apple_silicon(monkeypatch, platform, machine, supported):
    monkeypatch.setattr(apple_gpu.sys, "platform", platform)
    monkeypatch.setattr(apple_gpu.platform, "machine", lambda: machine)
    assert apple_gpu.supported() is supported


def test_nothing_found(mac):
    assert apple_gpu.find() is None


def test_found_where_it_was_downloaded(mac):
    put_pack(mac)
    assert apple_gpu.find() == apple_gpu.DOWNLOADED


def test_an_incomplete_or_removed_download_isnt_used(mac):
    put_pack(mac)
    (mac.folder / apple_gpu.DYLIBS[0]).unlink()
    assert apple_gpu.find() is None
    put_pack(mac)
    (mac.root / downloads.REMOVE_MARKER).touch()
    assert apple_gpu.find() is None


def test_installed_in_python_comes_first(mac, tmp_path):
    put_pack(mac)
    site = tmp_path / "site-packages"
    site.mkdir()
    (site / "_pywhispercpp.py").write_text("")  # stands in for the extension
    sys.path.insert(0, str(site))
    assert apple_gpu.find() == apple_gpu.PIP


def test_use_puts_the_download_on_the_path_and_is_still_known_as_downloaded(mac):
    put_pack(mac)
    (mac.folder / "_pywhispercpp.py").write_text("")  # importable from there
    apple_gpu.use(apple_gpu.DOWNLOADED)
    apple_gpu.use(apple_gpu.DOWNLOADED)
    assert sys.path.count(str(mac.folder)) == 1
    assert apple_gpu.find() == apple_gpu.DOWNLOADED  # not mistaken for pip's copy


def test_use_leaves_the_path_alone_for_pip(mac):
    before = list(sys.path)
    apple_gpu.use(apple_gpu.PIP)
    assert sys.path == before


def test_not_found_elsewhere(monkeypatch, mac):
    put_pack(mac)
    monkeypatch.setattr(apple_gpu.sys, "platform", "win32")
    assert apple_gpu.find() is None


def test_a_wheel_is_pinned_for_each_supported_python():
    for python in [(3, 10), (3, 11), (3, 12), (3, 13)]:
        pack = apple_gpu.pack_for(python)
        tag = f"cp{python[0]}{python[1]}"
        (wheel,) = pack.wheels
        name = f"pywhispercpp-{apple_gpu.VERSION}-{tag}-{tag}-macosx_11_0_arm64.whl"
        assert wheel.filename == name
        assert f"_pywhispercpp.cpython-{python[0]}{python[1]}-darwin.so" in pack.required
        assert pack.version.endswith(tag)  # another Python gets its own folder
    assert apple_gpu.pack_for((3, 14)) is None


def test_the_download_keeps_only_the_extension_and_its_libraries(tmp_path):
    pack = apple_gpu.pack_for((3, 13))
    files = {name: name.encode() for name in pack.required}
    files.update(
        {
            "pywhispercpp/model.py": b"the Python wrapper, not used",
            "pywhispercpp/examples/main.py": b"not used",
            "libwhisper.1.8.5.dylib": b"a second copy, not used",
            "pywhispercpp-1.5.1.dist-info/METADATA": b"not used",
        }
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    data = buffer.getvalue()
    (real,) = pack.wheels
    wheel = downloads.Wheel(real.url, hashlib.sha256(data).hexdigest(), len(data))
    pack = dataclasses.replace(pack, wheels=(wheel,), base=tmp_path)

    def opener(request, timeout):
        assert request.full_url == real.url
        return io.BytesIO(data)

    folder = downloads.download(pack, opener=opener)
    kept = sorted(str(p.relative_to(folder).as_posix()) for p in folder.rglob("*") if p.is_file())
    # Where the wheel has them: the extension finds them through @loader_path.
    assert kept == sorted(pack.required)
    assert (folder / "pywhispercpp/.dylibs/libggml-metal.0.13.1.dylib").is_file()
