"""Compare the Rust prototype with faster-whisper (the Python app's engine).

Build the prototype first (see prototype-rs/README.md), then from the repo root:

    uv run python prototype-rs/bench/compare.py recording.wav --model base

Each engine runs in its own process, with the app's settings (beam 5, VAD,
English, no conditioning on previous text, the same CPU thread count):

- Startup: wall time from launching the process until the model is loaded and
  warmed up and the process has exited.
- Transcription: time for each of --runs passes over the WAV, after warm-up.
- Size: the Rust binary, and the packaged Python app if `dist/` has one.

The whisper.cpp model and the Silero VAD model are downloaded into
prototype-rs/models/ the first time.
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
PYTHON_CHILD = r"""
import json, sys, time, wave
t0 = time.perf_counter()
import numpy as np
from faster_whisper import WhisperModel
t_import = time.perf_counter()

def read_wav(path):
    # 16-bit PCM, as `vibescribe-rs run --save-wav` writes. Like the app, this
    # hands faster-whisper a float array (its decode_audio needs PyAV).
    with wave.open(path) as w:
        if w.getsampwidth() != 2:
            sys.exit("compare.py needs a 16-bit PCM WAV")
        rate, channels = w.getframerate(), w.getnchannels()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    audio = data.reshape(-1, channels).mean(axis=1).astype(np.float32) / 32768
    if rate != 16000:
        n = int(len(audio) * 16000 / rate)
        audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio)
    return audio.astype(np.float32)

name, wav, device = sys.argv[1], sys.argv[2], sys.argv[5]
threads, runs, beam = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[6])
if device == "cuda":
    from vibescribe.engines.local_whisper import add_cuda_dll_dirs
    add_cuda_dll_dirs()
# The app's compute types: int8 on the CPU, float16 on the GPU.
compute = "float16" if device == "cuda" else "int8"
model = WhisperModel(name, device=device, compute_type=compute, cpu_threads=threads)
t_load = time.perf_counter()
list(model.transcribe(np.zeros(8000, dtype=np.float32), language="en")[0])
t_ready = time.perf_counter()
times, text, audio_s = [], "", 0.0
if wav:
    audio = read_wav(wav)
    audio_s = len(audio) / 16000
    for _ in range(runs):
        t = time.perf_counter()
        segments, _ = model.transcribe(
            audio, language="en", vad_filter=True,
            condition_on_previous_text=False, beam_size=beam,
        )
        text = "".join(s.text for s in segments).strip()
        times.append(time.perf_counter() - t)
print(json.dumps({
    "import_s": t_import - t0, "load_s": t_load - t_import, "warmup_s": t_ready - t_load,
    "audio_s": audio_s, "runs_s": times, "text": text,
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("wav", help="a recording, e.g. saved with `vibescribe-rs run --save-wav`")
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
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--startups", type=int, default=3, help="startup measurements each")
    args = parser.parse_args()

    exe = args.exe
    if not exe.exists():
        sys.exit(f"{exe} not found: build it with `cargo build --release` in prototype-rs/")
    ggml_name = args.ggml or f"ggml-{GGML_NAMES.get(args.model, args.model)}.bin"
    device = "cuda" if args.gpu else "cpu"
    print(f"Models: faster-whisper {args.model} ({device}), whisper.cpp {ggml_name}")
    ggml = download("ggerganov/whisper.cpp", ggml_name)
    vad = download(VAD_REPO, VAD_FILE)

    def py(wav: str, runs: int) -> list[str]:
        extra = [str(args.threads), str(runs), device, str(args.beam)]
        return [sys.executable, "-c", PYTHON_CHILD, args.model, wav, *extra]

    rs = [str(exe), "bench", "--json", "--model", str(ggml), "--vad", str(vad)]
    rs += ["--threads", str(args.threads), "--runs", str(args.runs), "--beam", str(args.beam)]
    if not args.gpu:
        rs.append("--cpu")

    # Once each first, so downloads and a cold disk cache don't count.
    timed(py("", 1))
    timed([*rs, "--ready-only"])

    py_start = [timed(py("", 1))[0] for _ in range(args.startups)]
    rs_start = [timed([*rs, "--ready-only"])[0] for _ in range(args.startups)]
    _, py_run = timed(py(args.wav, args.runs))
    _, rs_run = timed([*rs, args.wav])

    audio_s = rs_run["audio_s"]
    py_t, rs_t = statistics.median(py_run["runs_s"]), statistics.median(rs_run["runs_s"])
    dist = ROOT / "dist" / ("VibeScribe.app" if sys.platform == "darwin" else "VibeScribe")
    py_size = size_mb(dist)

    def mb(value: float | None) -> str:
        return f"{value:.0f} MB" if value is not None else "n/a (build with PyInstaller)"

    print()
    where = "GPU" if args.gpu else f"CPU, {args.threads} threads"
    print(f"Audio: {audio_s:.1f} s, {where}, beam {args.beam}, median of {args.runs} runs")
    print()
    print("| | Python (faster-whisper) | Rust (whisper.cpp) |")
    print("|---|---|---|")
    print(
        f"| Startup to ready (median of {args.startups}) "
        f"| {statistics.median(py_start):.2f} s | {statistics.median(rs_start):.2f} s |"
    )
    print(f"| Transcription | {py_t:.2f} s | {rs_t:.2f} s |")
    print(f"| Real-time factor | {py_t / audio_s:.3f} | {rs_t / audio_s:.3f} |")
    print(f"| App size | {mb(py_size)} | {mb(size_mb(exe))} |")
    print(f"| Model size | (Hugging Face cache) | {mb(size_mb(ggml))} |")
    print()
    print(f"Python: {py_run['text']}")
    print(f"Rust:   {rs_run['text']}")


if __name__ == "__main__":
    main()
