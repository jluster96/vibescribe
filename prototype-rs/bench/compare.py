"""Compare the Rust prototype with faster-whisper (the Python app's engine).

Build the prototype first (see prototype-rs/README.md). Then, from the repo root,
on the test set from `dataset.py` (speed and word error rate):

    uv run --with whisper-normalizer python prototype-rs/bench/compare.py --dataset --model base

or on your own recordings (speed only):

    uv run python prototype-rs/bench/compare.py recording.wav --model base

Each engine runs in its own process, with the app's settings (beam 5, VAD,
English, no conditioning on previous text, the same CPU thread count):

- Startup: wall time from launching the process until the model is loaded and
  warmed up and the process has exited.
- Per clip: the median of --runs transcriptions of each clip, after warm-up,
  the way push-to-talk transcribes one dictation at a time.
- Word error rate: against the dataset's reference text, after Whisper's
  English text normalizer (case, punctuation, numbers, fillers like "uh").
- Size: the Rust binary, and the packaged Python app if `dist/` has one.

The whisper.cpp and Silero VAD models are downloaded into prototype-rs/models/
the first time. Each run's transcripts are saved in prototype-rs/models/results/.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROTO = ROOT / "prototype-rs"
MODELS = PROTO / "models"
DATASET = MODELS / "dataset" / "manifest.json"
EXE = (
    PROTO
    / "target"
    / "release"
    / ("vibescribe-rs.exe" if sys.platform == "win32" else "vibescribe-rs")
)
# faster-whisper model name -> whisper.cpp model name, where they differ.
GGML_NAMES = {"turbo": "large-v3-turbo"}
VAD_REPO, VAD_FILE = "ggml-org/whisper-vad", "ggml-silero-v5.1.2.bin"

# Run in a child process, so its startup includes Python and the imports.
# Takes one argument, a JSON object with the settings.
PYTHON_CHILD = r"""
import json, sys, time, wave
t0 = time.perf_counter()
import numpy as np
from faster_whisper import WhisperModel
t_import = time.perf_counter()

def read_wav(path):
    # 16-bit PCM, as dataset.py and `vibescribe-rs run --save-wav` write. Like
    # the app, this hands faster-whisper a float array.
    with wave.open(path) as w:
        if w.getsampwidth() != 2:
            sys.exit("compare.py needs 16-bit PCM WAV files")
        rate, channels = w.getframerate(), w.getnchannels()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    audio = data.reshape(-1, channels).mean(axis=1).astype(np.float32) / 32768
    if rate != 16000:
        n = int(len(audio) * 16000 / rate)
        audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio)
    return audio.astype(np.float32)

c = json.loads(sys.argv[1])
if c["device"] == "cuda":
    from vibescribe.engines.local_whisper import add_cuda_dll_dirs
    add_cuda_dll_dirs()
# The app's compute types: int8 on the CPU, float16 on the GPU.
compute = "float16" if c["device"] == "cuda" else "int8"
model = WhisperModel(c["model"], device=c["device"], compute_type=compute, cpu_threads=c["threads"])
t_load = time.perf_counter()
list(model.transcribe(np.zeros(8000, dtype=np.float32), language="en")[0])
t_ready = time.perf_counter()
files = []
for wav in c["wavs"]:
    audio = read_wav(wav)
    runs, text = [], ""
    for _ in range(c["runs"]):
        t = time.perf_counter()
        segments, _ = model.transcribe(
            audio, language="en", vad_filter=True,
            condition_on_previous_text=False, beam_size=c["beam"],
        )
        text = "".join(s.text for s in segments).strip()
        runs.append(time.perf_counter() - t)
    files.append({"audio_s": len(audio) / 16000, "runs_s": runs, "text": text})
print(json.dumps({
    "import_s": t_import - t0, "load_s": t_load - t_import, "warmup_s": t_ready - t_load,
    "files": files,
}))
"""


def download(repo: str, filename: str) -> Path:
    from huggingface_hub import hf_hub_download

    MODELS.mkdir(parents=True, exist_ok=True)
    return Path(hf_hub_download(repo, filename, local_dir=MODELS))


def timed(cmd: list[str]) -> tuple[float, dict]:
    """Wall time of the command, and the JSON it printed last."""
    start = time.perf_counter()
    out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    elapsed = time.perf_counter() - start
    if out.returncode != 0:
        sys.exit(f"{cmd[0]} failed:\n{out.stderr}")
    return elapsed, json.loads(out.stdout.strip().splitlines()[-1])


def size_mb(path: Path) -> float | None:
    if not path.exists():
        return None
    files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
    return sum(p.stat().st_size for p in files) / 1e6


def word_errors(reference: str, hypothesis: str) -> tuple[int, int]:
    """(word edits, reference words): the Levenshtein distance over words."""
    ref, hyp = reference.split(), hypothesis.split()
    previous = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        current = [i]
        for j, h in enumerate(hyp, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (r != h)))
        previous = current
    return previous[-1], len(ref)


def wer_by_source(clips: list[dict], texts: list[str], normalize) -> dict[str, float]:  # noqa: ANN001
    """Word error rate for each source and overall, in percent."""
    totals: dict[str, list[int]] = {}
    for clip, text in zip(clips, texts, strict=True):
        edits, words = word_errors(normalize(clip["text"]), normalize(text))
        for key in (clip["source"], "all"):
            pair = totals.setdefault(key, [0, 0])
            pair[0] += edits
            pair[1] += words
    return {k: 100 * e / max(w, 1) for k, (e, w) in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("wavs", nargs="*", type=Path, help="recordings (16-bit PCM WAV)")
    parser.add_argument(
        "--dataset",
        nargs="?",
        const=DATASET,
        type=Path,
        help="a dataset.py manifest (default: the one in prototype-rs/models/dataset/)",
    )
    parser.add_argument("--model", default="base", help="faster-whisper model name (default: base)")
    parser.add_argument(
        "--ggml", help="whisper.cpp model file name, e.g. ggml-base-q8_0.bin (default: f16)"
    )
    parser.add_argument(
        "--exe", type=Path, default=EXE, help="the vibescribe-rs binary, e.g. a GPU build"
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--beam", type=int, default=5, help="beam size, 1 = greedy (default: 5)")
    parser.add_argument(
        "--gpu", action="store_true", help="faster-whisper on CUDA; the Rust build's GPU backend"
    )
    parser.add_argument("--runs", type=int, default=1, help="transcriptions of each clip")
    parser.add_argument("--startups", type=int, default=3, help="startup measurements each")
    parser.add_argument("--label", help="name for the results file (default: from the settings)")
    args = parser.parse_args()

    clips: list[dict] = []
    if args.dataset:
        manifest = json.loads(args.dataset.read_text(encoding="utf-8"))
        clips = [{**c, "path": str(args.dataset.parent / c["path"])} for c in manifest]
    clips += [{"id": p.stem, "source": "wav", "path": str(p), "text": None} for p in args.wavs]
    if not clips:
        parser.error("give WAV files or --dataset")
    normalize = None
    if any(c["text"] for c in clips):
        try:
            from whisper_normalizer.english import EnglishTextNormalizer
        except ImportError:
            sys.exit("Word error rates need `uv run --with whisper-normalizer ...`")
        normalize = EnglishTextNormalizer()

    exe = args.exe
    if not exe.exists():
        sys.exit(f"{exe} not found: build it with `cargo build --release` in prototype-rs/")
    ggml_name = args.ggml or f"ggml-{GGML_NAMES.get(args.model, args.model)}.bin"
    device = "cuda" if args.gpu else "cpu"
    print(f"Models: faster-whisper {args.model} ({device}), whisper.cpp {ggml_name} ({exe.name})")
    ggml = download("ggerganov/whisper.cpp", ggml_name)
    vad = download(VAD_REPO, VAD_FILE)

    def py(wavs: list[str], runs: int) -> list[str]:
        settings = {
            "model": args.model,
            "device": device,
            "threads": args.threads,
            "beam": args.beam,
            "runs": runs,
            "wavs": wavs,
        }
        return [sys.executable, "-c", PYTHON_CHILD, json.dumps(settings)]

    rs = [str(exe), "bench", "--json", "--model", str(ggml), "--vad", str(vad)]
    rs += ["--threads", str(args.threads), "--beam", str(args.beam)]
    if not args.gpu:
        rs.append("--cpu")

    # Once each first, so downloads and a cold disk cache don't count.
    timed(py([], 1))
    timed([*rs, "--ready-only"])
    py_start = [timed(py([], 1))[0] for _ in range(args.startups)]
    rs_start = [timed([*rs, "--ready-only"])[0] for _ in range(args.startups)]

    wavs = [c["path"] for c in clips]
    _, py_run = timed(py(wavs, args.runs))
    _, rs_run = timed([*rs, "--runs", str(args.runs), *wavs])

    audio_s = sum(f["audio_s"] for f in rs_run["files"])
    results = {}
    for name, run in (("python", py_run), ("rust", rs_run)):
        per_clip = [statistics.median(f["runs_s"]) for f in run["files"]]
        texts = [f["text"] for f in run["files"]]
        results[name] = {
            "per_clip": per_clip,
            "texts": texts,
            "wer": wer_by_source(clips, texts, normalize) if normalize else {},
        }

    label = args.label or (
        f"{args.model}-{ggml_name.removesuffix('.bin')}-{device}-beam{args.beam}-{exe.stem}"
    )
    out = MODELS / "results" / f"{label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "settings": vars(args) | {"dataset": str(args.dataset), "exe": str(exe)},
                "clips": [
                    {
                        "id": c["id"],
                        "reference": c["text"],
                        "python": results["python"]["texts"][i],
                        "rust": results["rust"]["texts"][i],
                        "python_s": results["python"]["per_clip"][i],
                        "rust_s": results["rust"]["per_clip"][i],
                    }
                    for i, c in enumerate(clips)
                ],
            },
            indent=1,
            default=str,
        ),
        encoding="utf-8",
    )

    def mb(value: float | None) -> str:
        return f"{value:.0f} MB" if value is not None else "n/a"

    def row(title: str, py_value: str, rs_value: str) -> None:
        print(f"| {title} | {py_value} | {rs_value} |")

    p, r = results["python"], results["rust"]
    where = "GPU" if args.gpu else f"CPU, {args.threads} threads"
    print()
    print(f"{len(clips)} clips, {audio_s / 60:.1f} min of audio, {where}, beam {args.beam}")
    print()
    print("| | Python (faster-whisper) | Rust (whisper.cpp) |")
    print("|---|---|---|")
    row(
        f"Startup to ready (median of {args.startups})",
        f"{statistics.median(py_start):.2f} s",
        f"{statistics.median(rs_start):.2f} s",
    )
    row(
        "Time per clip (mean)",
        f"{statistics.mean(p['per_clip']):.2f} s",
        f"{statistics.mean(r['per_clip']):.2f} s",
    )
    row(
        "Real-time factor",
        f"{sum(p['per_clip']) / audio_s:.3f}",
        f"{sum(r['per_clip']) / audio_s:.3f}",
    )
    for source in sorted(p["wer"], key=lambda s: (s == "all", s)):
        row(f"WER, {source}", f"{p['wer'][source]:.1f}%", f"{r['wer'][source]:.1f}%")
    dist = ROOT / "dist" / ("VibeScribe.app" if sys.platform == "darwin" else "VibeScribe")
    row("App size", mb(size_mb(dist)), mb(size_mb(exe)))
    row("Model size", "(Hugging Face cache)", mb(size_mb(ggml)))
    print()
    print(f"Transcripts: {out}")


if __name__ == "__main__":
    main()
