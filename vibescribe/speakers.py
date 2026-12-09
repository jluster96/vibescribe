"""Telling apart the people on the other side of a call.

The system audio track of a call can carry several voices. Each stretch of
speech is turned into a voice fingerprint (an embedding) by a small speaker
model run with onnxruntime, which faster-whisper already brings in, and
fingerprints that sound alike are grouped into Speaker 1, Speaker 2...

The features the model reads (80 log mel filterbanks every 10 ms, as Kaldi
computes them) are made here with numpy, so no new packages are needed.
"""

from __future__ import annotations

import numpy as np

RATE = 16_000
FRAME = 400  # 25 ms
SHIFT = 160  # 10 ms
FFT = 512
MEL_BINS = 80
LOW_HZ = 20.0
PREEMPHASIS = 0.97


def _mel(hz: np.ndarray | float) -> np.ndarray:
    return 1127.0 * np.log(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def mel_banks(bins: int = MEL_BINS, fft: int = FFT, rate: int = RATE) -> np.ndarray:
    """Triangular filters on the mel scale, as Kaldi makes them: (bins, fft // 2)."""
    low, high = _mel(LOW_HZ), _mel(rate / 2)
    edges = low + (high - low) / (bins + 1) * np.arange(bins + 2)
    freqs = _mel(np.arange(fft // 2) * rate / fft)
    left, center, right = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    up = (freqs - left) / (center - left)
    down = (right - freqs) / (right - center)
    return np.maximum(0.0, np.minimum(up, down))


_BANKS = mel_banks()
# Hamming, as WeSpeaker computes its features (not Kaldi's default Povey window).
_WINDOW = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(FRAME) / (FRAME - 1))


def fbank(audio: np.ndarray) -> np.ndarray:
    """Kaldi-style log mel filterbank features, (frames, 80), mean removed over time.

    ``audio`` is mono float at 16 kHz. Too short for one frame gives (0, 80).
    """
    samples = audio.astype(np.float64) * 32768  # Kaldi works on 16-bit sample values
    count = 1 + (samples.size - FRAME) // SHIFT if samples.size >= FRAME else 0
    if count == 0:
        return np.zeros((0, MEL_BINS), dtype=np.float32)
    index = np.arange(FRAME)[None, :] + SHIFT * np.arange(count)[:, None]
    frames = samples[index]
    frames -= frames.mean(axis=1, keepdims=True)
    frames[:, 1:] -= PREEMPHASIS * frames[:, :-1].copy()
    frames[:, 0] *= 1 - PREEMPHASIS
    frames *= _WINDOW
    power = np.abs(np.fft.rfft(frames, n=FFT)) ** 2
    energies = power[:, : FFT // 2] @ _BANKS.T
    feats = np.log(np.maximum(energies, np.finfo(np.float32).eps))
    feats -= feats.mean(axis=0, keepdims=True)
    return feats.astype(np.float32)


# --- the model ---------------------------------------------------------------

# WeSpeaker's ResNet34 trained on VoxCeleb (Apache-2.0), 26 MB, 256-number fingerprints.
MODEL_REPO = "Wespeaker/wespeaker-voxceleb-resnet34"
MODEL_FILE = "voxceleb_resnet34.onnx"
_BATCH = 32


class SpeakerModel:
    """Voice fingerprints for stretches of audio, one unit-length vector each."""

    def __init__(self, path: str) -> None:
        import onnxruntime  # comes with faster-whisper

        self._session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name

    def embed(self, clips: list[np.ndarray]) -> np.ndarray:
        """(len(clips), dims) fingerprints; clips of the same length run together."""
        feats = [fbank(clip) for clip in clips]
        out: list[np.ndarray | None] = [None] * len(clips)
        by_length: dict[int, list[int]] = {}
        for i, f in enumerate(feats):
            by_length.setdefault(f.shape[0], []).append(i)
        for length, indexes in by_length.items():
            if length == 0:
                continue
            for b in range(0, len(indexes), _BATCH):
                batch = indexes[b : b + _BATCH]
                result = self._session.run(None, {self._input: np.stack([feats[i] for i in batch])})
                for i, vector in zip(batch, result[0], strict=True):
                    out[i] = vector
        dims = next((v.size for v in out if v is not None), 1)
        vectors = np.stack([v if v is not None else np.zeros(dims) for v in out])
        return _unit(vectors.astype(np.float32))


def _unit(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, 1e-9)


# --- windows of speech ---------------------------------------------------------

# Each fingerprint covers this much audio, and a new one starts every HOP.
WINDOW_SECONDS = 1.5
HOP_SECONDS = 0.75
# Words closer together than this are one stretch of speech. Kept short, so
# a window rarely spans the end of one person's turn and the start of the next.
JOIN_GAP_SECONDS = 0.25


def speech_spans(segments, join: float = JOIN_GAP_SECONDS) -> list[tuple[float, float]]:  # noqa: ANN001
    """Where there's speech, from the segments' word times (or their own times)."""
    spans = sorted((w[0], w[1]) for s in segments for w in (s.words or ((s.start, s.end, s.text),)))
    merged: list[list[float]] = []
    for start, end in spans:
        if end <= start:
            continue
        if merged and start - merged[-1][1] <= join:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(a, b) for a, b in merged]


def speech_windows(
    spans: list[tuple[float, float]],
    duration: float,
    window: float = WINDOW_SECONDS,
    hop: float = HOP_SECONDS,
) -> list[tuple[float, float]]:
    """Windows of ``window`` seconds covering each stretch of speech.

    A stretch shorter than a window gets one window centred on it (so short
    replies like "yes" still get a fingerprint); a longer one gets a window
    every ``hop`` seconds, the last one ending where the stretch ends.
    """
    out = []
    for start, end in spans:
        if end - start <= window:
            middle = (start + end) / 2
            a = min(max(0.0, middle - window / 2), max(0.0, duration - window))
            out.append((a, min(duration, a + window)))
            continue
        starts = list(np.arange(start, end - window, hop)) + [end - window]
        out += [(float(a), float(a) + window) for a in starts]
    return out


# --- grouping voices into speakers -------------------------------------------------

# A window at least this alike (cosine) to a group's average joins that group.
SAME_SPEAKER = 0.45
# Two groups are merged only if their averages are at least this alike. It's
# higher than SAME_SPEAKER because averages lose the noise of single windows,
# so two similar voices' averages look more alike than their windows do.
MERGE_SPEAKERS = 0.65
# A group with fewer windows than this joins the nearest other group: one odd
# window is more likely noise or overlap than another person.
MIN_WINDOWS = 2


def cluster(
    embeddings: np.ndarray,
    threshold: float = SAME_SPEAKER,
    merge_threshold: float = MERGE_SPEAKERS,
) -> np.ndarray:
    """A speaker number for each fingerprint, numbered in order of first appearance.

    Fingerprints are taken in time order: each joins the most alike group if
    it's alike enough, or starts a new one. Then groups that sound alike are
    merged, tiny ones join their nearest, and every fingerprint is reassigned
    to the nearest group. Order matters little after that, and the work grows
    with fingerprints times speakers, not fingerprints squared.
    """
    n = len(embeddings)
    if n == 0:
        return np.zeros(0, dtype=int)
    sums: list[np.ndarray] = []
    labels = np.zeros(n, dtype=int)
    for i, e in enumerate(embeddings):
        if sums:
            sims = _unit(np.stack(sums)) @ e
            best = int(np.argmax(sims))
            if sims[best] >= threshold:
                sums[best] = sums[best] + e
                labels[i] = best
                continue
        sums.append(e.copy())
        labels[i] = len(sums) - 1
    labels = _merge_alike(embeddings, labels, merge_threshold)
    labels = _absorb_small(embeddings, labels)
    for _ in range(3):
        centroids = _centroids(embeddings, labels)
        labels = np.array([int(np.argmax(centroids @ e)) for e in embeddings])
        labels = _renumber(labels)
    return labels


def _centroids(embeddings: np.ndarray, labels: np.ndarray) -> np.ndarray:
    return _unit(np.stack([embeddings[labels == k].mean(axis=0) for k in range(labels.max() + 1)]))


def _renumber(labels: np.ndarray) -> np.ndarray:
    """Numbers 0, 1, 2... in order of first appearance, with no gaps."""
    order: dict[int, int] = {}
    for label in labels:
        order.setdefault(int(label), len(order))
    return np.array([order[int(label)] for label in labels], dtype=int)


def _merge_alike(embeddings: np.ndarray, labels: np.ndarray, threshold: float) -> np.ndarray:
    labels = _renumber(labels)
    while labels.max() > 0:
        c = _centroids(embeddings, labels)
        sims = c @ c.T
        np.fill_diagonal(sims, -1)
        a, b = np.unravel_index(int(np.argmax(sims)), sims.shape)
        if sims[a, b] < threshold:
            break
        labels = _renumber(np.where(labels == max(a, b), min(a, b), labels))
    return labels


def _absorb_small(embeddings: np.ndarray, labels: np.ndarray) -> np.ndarray:
    labels = _renumber(labels)
    while labels.max() > 0:
        counts = np.bincount(labels)
        small = int(np.argmin(counts))
        if counts[small] >= MIN_WINDOWS:
            break
        c = _centroids(embeddings, labels)
        sims = c @ c[small]
        sims[small] = -2
        labels = _renumber(np.where(labels == small, int(np.argmax(sims)), labels))
    return labels


# --- labelling the transcript ----------------------------------------------------


def speaker_name(number: int) -> str:
    return f"Speaker {number + 1}"


def label_segments(segments, windows: list[tuple[float, float]], labels) -> list:  # noqa: ANN001
    """The segments with a speaker each, split where the speaker changes.

    Each word gets the speaker of the window centred nearest to it. A segment
    without word times goes to the speaker of most of its windows.
    """
    from dataclasses import replace

    if not windows:
        return list(segments)
    centers = np.array([(a + b) / 2 for a, b in windows])
    labels = np.asarray(labels)

    def nearest(t: float) -> int:
        return int(labels[int(np.argmin(np.abs(centers - t)))])

    out = []
    for segment in segments:
        if not segment.words:
            inside = [k for k, c in enumerate(centers) if segment.start <= c <= segment.end]
            votes = labels[inside] if inside else [nearest((segment.start + segment.end) / 2)]
            who = int(np.bincount(votes).argmax())
            out.append(replace(segment, speaker=speaker_name(who)))
            continue
        word_labels = _smooth([nearest((w[0] + w[1]) / 2) for w in segment.words])
        start = 0
        for i in range(1, len(word_labels) + 1):
            if i < len(word_labels) and word_labels[i] == word_labels[start]:
                continue
            words = segment.words[start:i]
            out.append(
                replace(
                    segment,
                    start=words[0][0] if start else segment.start,
                    end=words[-1][1] if i < len(word_labels) else segment.end,
                    text="".join(w[2] for w in words),
                    words=tuple(words),
                    speaker=speaker_name(word_labels[start]),
                )
            )
            start = i
    return out


def _smooth(labels: list[int]) -> list[int]:
    """A single word between two words of one speaker is that speaker's too."""
    out = list(labels)
    for i in range(1, len(out) - 1):
        if out[i - 1] == out[i + 1] != out[i]:
            out[i] = out[i - 1]
    return out
