"""Finding NVIDIA's GPU libraries (vibescribe.cuda_libs), with stand-in folders."""

import dataclasses
import os
import sys
from pathlib import Path

import pytest

from vibescribe import cuda_libs, downloads


@pytest.fixture
def places(tmp_path, monkeypatch):
    """Empty stand-ins for the data folder, site-packages and PATH, on 'Windows'."""
    monkeypatch.setattr(sys, "platform", "win32")
    pack = dataclasses.replace(cuda_libs.PACK, base=tmp_path / "data")
    monkeypatch.setattr(cuda_libs, "PACK", pack)
    site = tmp_path / "site-packages"
    site.mkdir()
    monkeypatch.setattr(sys, "path", [str(site)])
    system = tmp_path / "system"
    system.mkdir()
    monkeypatch.setenv("PATH", str(system))
    monkeypatch.delenv("CUDA_PATH", raising=False)
    return {"downloaded": pack.folder, "pip": site / "nvidia" / "cublas" / "bin", "system": system}


def put(folder, names=cuda_libs.REQUIRED):
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_bytes(b"dll")


def test_nothing_found(places):
    assert cuda_libs.find() is None


@pytest.mark.parametrize("source", [cuda_libs.DOWNLOADED, cuda_libs.PIP, cuda_libs.SYSTEM])
def test_found_in_each_place(places, source):
    put(places[source])
    assert cuda_libs.find() == cuda_libs.Found(source, (places[source],))


def test_search_order(places):
    put(places["system"])
    assert cuda_libs.find().source == cuda_libs.SYSTEM
    put(places["pip"])
    assert cuda_libs.find().source == cuda_libs.PIP
    put(places["downloaded"])
    assert cuda_libs.find().source == cuda_libs.DOWNLOADED


def test_a_place_needs_every_library(places):
    put(places["downloaded"], names=["cublas64_12.dll"])
    put(places["pip"], names=["cublasLt64_12.dll"])
    assert cuda_libs.find() is None


def test_libraries_may_be_in_two_folders_of_one_place(places, tmp_path, monkeypatch):
    other = tmp_path / "other"
    put(places["system"], names=["cublas64_12.dll"])
    put(other, names=["cublasLt64_12.dll"])
    monkeypatch.setenv("PATH", os.pathsep.join([str(places["system"]), str(other)]))
    assert cuda_libs.find() == cuda_libs.Found(cuda_libs.SYSTEM, (places["system"], other))


def test_cuda_path(places, tmp_path, monkeypatch):
    toolkit = tmp_path / "CUDA" / "v12.9"
    put(toolkit / "bin")
    monkeypatch.setenv("CUDA_PATH", str(toolkit))
    assert cuda_libs.find() == cuda_libs.Found(cuda_libs.SYSTEM, (toolkit / "bin",))


def test_a_removed_copy_is_not_used(places):
    put(places["downloaded"])
    (cuda_libs.PACK.root / downloads.REMOVE_MARKER).touch()
    assert cuda_libs.find() is None


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_only_looked_for_on_windows(places, monkeypatch, platform):
    put(places["pip"])
    monkeypatch.setattr(sys, "platform", platform)
    assert not cuda_libs.managed()
    assert cuda_libs.find() is None
    assert cuda_libs.nvidia_driver() is False


def test_nvidia_driver(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("SystemRoot", str(tmp_path))
    assert cuda_libs.nvidia_driver() is False
    put(tmp_path / "System32", names=["nvcuda.dll"])
    assert cuda_libs.nvidia_driver() is True


def test_the_pinned_wheel_fits_the_bundled_ctranslate2():
    # CTranslate2 4.x is built for CUDA 12: it loads cublas64_12.dll.
    assert all("_12.dll" in name for name in cuda_libs.REQUIRED)
    (wheel,) = cuda_libs.PACK.wheels
    assert "nvidia_cublas_cu12-" in wheel.filename and wheel.filename.endswith("win_amd64.whl")
    assert wheel.url.startswith("https://files.pythonhosted.org/")
    assert len(wheel.sha256) == 64
    version = cuda_libs.PACK.version.removeprefix("cublas-")
    assert f"-{version}-" in wheel.filename
    # The "cuda" extra installs the same version.
    pyproject = (Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert f'"nvidia-cublas-cu12=={version} ' in pyproject
