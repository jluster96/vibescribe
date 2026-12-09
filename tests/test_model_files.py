"""Finding, measuring and deleting downloaded Whisper models (Settings > Model)."""

import pytest

from vibescribe import model_files
from vibescribe.models import MODELS

BASE = MODELS["base"].repo
SMALL = MODELS["small"].repo


def fake_model(root, repo, size=1000, complete=True):
    """A model in the Hugging Face cache layout faster-whisper downloads into."""
    folder = root / model_files.cache_folder_name(repo)
    blob = folder / "blobs" / "abc123"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"x" * size)
    snapshot = folder / "snapshots" / "rev1"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    if complete:
        (snapshot / "model.bin").write_bytes(b"")
    return folder


@pytest.fixture
def roots(tmp_path):
    a, b = tmp_path / "models", tmp_path / "store-python-models"
    a.mkdir()
    b.mkdir()
    return [a, b]


def test_cache_folder_name():
    assert model_files.cache_folder_name("Systran/faster-whisper-base") == (
        "models--Systran--faster-whisper-base"
    )


def test_downloaded_in_any_root(roots):
    assert model_files.downloaded_folders(BASE, roots) == []
    fake_model(roots[1], BASE)
    assert model_files.downloaded_folders(BASE, roots) == [
        roots[1] / model_files.cache_folder_name(BASE)
    ]
    assert model_files.downloaded_folders(SMALL, roots) == []


def test_a_download_that_stopped_partway_is_not_downloaded(roots):
    fake_model(roots[0], BASE, complete=False)
    assert model_files.downloaded_folders(BASE, roots) == []
    assert model_files.model_size(BASE, roots) == 0


def test_size_counts_every_copy(roots):
    fake_model(roots[0], BASE, size=5000)
    fake_model(roots[1], BASE, size=3000)
    fake_model(roots[0], SMALL, size=9000)
    assert model_files.model_size(BASE, roots) == 5000 + 3000 + 4  # + each copy's config.json
    assert model_files.model_size(SMALL, roots) == 9000 + 2


def test_size_does_not_count_symlinks_twice(roots):
    folder = fake_model(roots[0], BASE, size=4000)
    link = folder / "snapshots" / "rev1" / "linked.bin"
    try:
        link.symlink_to(folder / "blobs" / "abc123")
    except OSError:
        pytest.skip("can't make symlinks here")
    assert model_files.model_size(BASE, roots) == 4000 + 2


def test_delete_removes_only_that_model(roots):
    fake_model(roots[0], BASE, size=5000)
    fake_model(roots[1], BASE, size=3000)
    fake_model(roots[0], SMALL, size=9000)
    (roots[0] / "CACHEDIR.TAG").write_text("tag")
    freed = model_files.delete_model(BASE, roots)
    assert freed == 5000 + 3000 + 4
    assert model_files.downloaded_folders(BASE, roots) == []
    assert not (roots[0] / model_files.cache_folder_name(BASE)).exists()
    assert model_files.downloaded_folders(SMALL, roots)
    assert (roots[0] / "CACHEDIR.TAG").exists()
    assert model_files.delete_model(BASE, roots) == 0  # nothing left: no error


@pytest.mark.parametrize(
    ("size", "text"),
    [(0, "0 MB"), (75_000_000, "75 MB"), (145_200_000, "145 MB"), (1_500_000_000, "1.5 GB")],
)
def test_format_size(size, text):
    assert model_files.format_size(size) == text
    assert model_files.format_size(3_000_000_000) == "3 GB"


def test_model_repos_match_faster_whisper():
    utils = pytest.importorskip("faster_whisper.utils")
    for name, model in MODELS.items():
        assert utils._MODELS[name] == model.repo


def test_every_model_has_sizes():
    for model in MODELS.values():
        assert model.download_mb > 0
        assert model.gpu_gb > 0
