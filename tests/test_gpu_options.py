"""Which GPU switch Settings shows, and what it asks before downloading (vibescribe.gpu_options)."""

import pytest

from vibescribe import apple_gpu, cuda_libs, gpu_options


@pytest.mark.parametrize(
    ("platform", "machine", "option"),
    [
        ("win32", "AMD64", "NVIDIA"),
        ("linux", "x86_64", "NVIDIA"),
        ("darwin", "arm64", "APPLE"),
        ("darwin", "x86_64", None),  # Intel Macs get no switch
    ],
)
def test_the_switch_per_platform(monkeypatch, platform, machine, option):
    monkeypatch.setattr(gpu_options.sys, "platform", platform)
    monkeypatch.setattr("vibescribe.engines.local_whisper.sys.platform", platform)
    monkeypatch.setattr(apple_gpu.sys, "platform", platform)
    monkeypatch.setattr(apple_gpu.platform, "machine", lambda: machine)
    expected = getattr(gpu_options, option) if option else None
    assert gpu_options.current() is expected


def test_nvidia_prompt_gives_the_sizes():
    prompt = gpu_options.NVIDIA.download_prompt()
    assert prompt.startswith("Download NVIDIA's GPU libraries?")
    assert "553 MB" in prompt and "771 MB on disk" in prompt


def test_apple_prompt_says_the_models_are_separate():
    prompt = gpu_options.APPLE.download_prompt()
    assert prompt.startswith("Download the Apple Silicon engine?")
    assert "about 4 MB" in prompt
    assert "each model you pick is downloaded once for it too" in prompt


def test_nvidia_is_ready_outside_windows_without_looking(monkeypatch):
    monkeypatch.setattr(cuda_libs, "managed", lambda: False)
    monkeypatch.setattr(cuda_libs, "find", lambda: pytest.fail("not looked for"))
    assert gpu_options.NVIDIA.ready()


def test_nvidia_needs_its_libraries_on_windows(monkeypatch):
    monkeypatch.setattr(cuda_libs, "managed", lambda: True)
    monkeypatch.setattr(cuda_libs, "find", lambda: None)
    assert not gpu_options.NVIDIA.ready()


@pytest.mark.parametrize(("found", "ready"), [(None, False), ("pip", True), ("downloaded", True)])
def test_apple_is_ready_when_whisper_cpp_is_found(monkeypatch, found, ready):
    monkeypatch.setattr(apple_gpu, "find", lambda: found)
    assert gpu_options.APPLE.ready() is ready
