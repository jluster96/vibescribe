"""Download a test set of dictation-length speech clips with reference transcripts.

    uv run python prototype-rs/bench/dataset.py

Takes clips of 4 to 20 seconds, spread across each source so there are many
speakers, from three Hugging Face datasets:

- LibriSpeech test-clean: clean read speech (CC BY 4.0)
- LibriSpeech test-other: harder read speech: accents, noisier recordings
- Earnings-22 (chunked): spontaneous speech from earnings calls, with fillers,
  accents and phone-quality audio: the closest to dictation (CC BY-SA 4.0)

Each clip is saved as 16 kHz mono 16-bit WAV in prototype-rs/models/dataset/
(ignored by git), and listed with its reference text in manifest.json there,
which `compare.py --dataset` reads. Rows come from the Hugging Face dataset
viewer API, so only the sampled clips are downloaded.
"""

from __future__ import annotations

import argparse
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from pathlib import Path

import av
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "models" / "dataset"
API = "https://datasets-server.huggingface.co/rows"
# (name, dataset, config, split, text field, rows in the split)
SOURCES = [
    ("librispeech-clean", "openslr/librispeech_asr", "clean", "test", "text", 2620),
    ("librispeech-other", "openslr/librispeech_asr", "other", "test", "text", 2939),
    ("earnings22", "distil-whisper/earnings22", "chunked", "test", "transcription", 57391),
]
MIN_SECONDS, MAX_SECONDS = 4.0, 20.0


def fetch(url: str) -> bytes:
    """The URL's body, waiting and retrying when the API says too many requests."""
    request = urllib.request.Request(url, headers={"User-Agent": "vibescribe-bench"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code != 429 or attempt == 5:
                raise
            wait = int(exc.headers.get("Retry-After") or 10 * (attempt + 1))
            print(f"  rate limited, waiting {wait} s")
            time.sleep(wait)
    raise AssertionError("unreachable")


def get_json(url: str) -> dict:
    time.sleep(1)  # stay well under the API's rate limit
    return json.loads(fetch(url))


def decode_16k(data: bytes) -> np.ndarray:
    """Any audio file's bytes as 16 kHz mono int16 samples."""
    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    chunks = []
    with av.open(io.BytesIO(data)) as container:
        for frame in container.decode(audio=0):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
    for out in resampler.resample(None):  # flush
        chunks.append(out.to_ndarray().reshape(-1))
    return np.concatenate(chunks).astype(np.int16)


def write_wav(path: Path, samples: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(samples.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--per-source", type=int, default=15, help="clips from each source")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, dataset, config, split, field, total in SOURCES:
        taken = 0
        # Evenly spaced offsets, then the next rows after each, until a clip
        # of the right length turns up: many speakers, same clips every time.
        step = total // args.per_source
        for i in range(args.per_source):
            query = urllib.parse.urlencode(
                {
                    "dataset": dataset,
                    "config": config,
                    "split": split,
                    "offset": i * step,
                    "length": 10,
                }
            )
            for item in get_json(f"{API}?{query}")["rows"]:
                row = item["row"]
                text = row[field].strip()
                if not text:
                    continue
                samples = decode_16k(fetch(row["audio"][0]["src"]))
                seconds = samples.size / 16000
                if not MIN_SECONDS <= seconds <= MAX_SECONDS:
                    continue
                clip_id = f"{name}-{item['row_idx']:05d}"
                path = OUT / f"{clip_id}.wav"
                write_wav(path, samples)
                manifest.append(
                    {
                        "id": clip_id,
                        "source": name,
                        "path": path.name,
                        "seconds": seconds,
                        "text": text,
                    }
                )
                taken += 1
                break
        print(f"{name}: {taken} clips")

    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    total_s = sum(c["seconds"] for c in manifest)
    print(f"{len(manifest)} clips, {total_s / 60:.1f} min, in {OUT}")


if __name__ == "__main__":
    main()
