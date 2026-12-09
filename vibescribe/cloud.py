"""Optional bring-your-own-key transcription through an OpenAI-compatible API.

Off by default. Used only when the user switches the engine to "Cloud API"
in Settings; audio is then sent to the endpoint they configured. API keys are
kept in the OS credential store (Windows Credential Manager via ``keyring``),
never in settings.json.
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from urllib.parse import urlparse

import numpy as np

from vibescribe import __version__
from vibescribe.audio import to_wav_bytes

log = logging.getLogger(__name__)

KEYRING_SERVICE = "VibeScribe"
TIMEOUT_SECONDS = 60


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    model: str


PROVIDERS: tuple[Provider, ...] = (
    Provider("OpenAI", "https://api.openai.com/v1", "whisper-1"),
    Provider("Groq", "https://api.groq.com/openai/v1", "whisper-large-v3-turbo"),
)
DEFAULT_PROVIDER = PROVIDERS[0]


class CloudError(RuntimeError):
    """A cloud request failed; the message is shown to the user.

    ``retryable`` is True when trying again may work: the network, a timeout,
    rate limiting or a server error, but not a bad key or a bad request.
    """

    def __init__(self, message: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


# --- API key storage ----------------------------------------------------------


def _key_account(base_url: str) -> str:
    # One key per provider host, so switching providers keeps both keys.
    return urlparse(base_url).netloc or base_url


def get_api_key(base_url: str) -> str | None:
    try:
        import keyring

        return keyring.get_password(KEYRING_SERVICE, _key_account(base_url))
    except Exception:
        log.exception("Could not read API key from the credential store")
        return None


def set_api_key(base_url: str, key: str | None) -> None:
    import keyring

    account = _key_account(base_url)
    if key:
        keyring.set_password(KEYRING_SERVICE, account, key)
    else:
        try:
            keyring.delete_password(KEYRING_SERVICE, account)
        except keyring.errors.PasswordDeleteError:
            pass


# --- Request ------------------------------------------------------------------


def build_multipart(
    fields: dict[str, str] | list[tuple[str, str]], file_bytes: bytes
) -> tuple[bytes, str]:
    """Encode form fields plus an audio.wav file as multipart/form-data.

    ``fields`` can be a list of pairs, to send one name more than once.
    """
    boundary = f"vibescribe-{uuid.uuid4().hex}"
    parts: list[bytes] = []
    for name, value in fields.items() if isinstance(fields, dict) else fields:
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{value}\r\n".encode()
        )
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="audio.wav"\r\n'
        "Content-Type: audio/wav\r\n\r\n".encode()
        + file_bytes
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def transcribe(
    audio: np.ndarray,
    base_url: str,
    model: str,
    api_key: str,
    language: str | None = None,
    prompt: str | None = None,
) -> str:
    data = _request(audio, base_url, model, api_key, language, prompt, "json")
    text = data.get("text")
    if not isinstance(text, str):
        raise CloudError("The API response didn't include any text")
    return text.strip()


# A segment from the API: (start, end, text, words), words as (start, end, text).
CloudSegment = tuple[float, float, str, tuple[tuple[float, float, str], ...]]


def transcribe_segments(
    audio: np.ndarray,
    base_url: str,
    model: str,
    api_key: str,
    language: str | None = None,
    prompt: str | None = None,
) -> list[CloudSegment]:
    """Timestamped segments ``(start, end, text, words)``, for call transcripts.

    Asks for ``verbose_json`` with segment and word times, which OpenAI and
    Groq support. An endpoint that returns no segments raises a CloudError
    that says so, rather than giving a transcript with every turn at 00:00:00.
    Word times are optional: without them ``words`` is empty.
    """
    extra = [("timestamp_granularities[]", "segment"), ("timestamp_granularities[]", "word")]
    data = _request(audio, base_url, model, api_key, language, prompt, "verbose_json", extra)
    return parse_segments(data, model)


def parse_segments(data: dict, model: str = "") -> list[CloudSegment]:
    segments = data.get("segments")
    text = data.get("text")
    said_something = isinstance(text, str) and bool(text.strip())
    # No segments is fine only for silence; words without segments can't be placed in time.
    if not isinstance(segments, list) or (not segments and said_something):
        if not said_something and not segments:
            return []  # nothing was said
        name = f"The model {model!r}" if model else "This provider"
        raise CloudError(
            f"{name} didn't return timestamps, which call transcripts need. "
            "Use whisper-1 (OpenAI) or Groq's Whisper models, or switch to Local in Settings."
        )
    out = []
    for segment in segments:
        try:
            start, end = float(segment["start"]), float(segment["end"])
            text = str(segment["text"])
        except (KeyError, TypeError, ValueError):
            raise CloudError("The API returned segments without timestamps") from None
        out.append((start, end, text))
    words = _parse_words(data.get("words"))
    return [(s, e, t, _segment_words(s, e, t, words)) for s, e, t in out]


def _parse_words(raw) -> list[tuple[float, float, str]]:
    """The response's word list, or [] if it's missing or malformed."""
    if not isinstance(raw, list):
        return []
    try:
        return [(float(w["start"]), float(w["end"]), str(w["word"]).strip()) for w in raw]
    except (KeyError, TypeError, ValueError):
        return []


def _segment_words(
    start: float, end: float, text: str, words: list[tuple[float, float, str]]
) -> tuple[tuple[float, float, str], ...]:
    """The words whose middle falls in the segment, with the segment's spelling.

    The API's words come without punctuation or capitals, so the segment's own
    words are used. If the two don't line up one to one, it gets no words (and
    isn't split), rather than text rebuilt from words that may miss some.
    """
    inside = [w for w in words if start <= (w[0] + w[1]) / 2 <= end]
    tokens = text.split()
    if not inside or len(tokens) != len(inside):
        return ()
    return tuple((s, e, f" {t}") for (s, e, _), t in zip(inside, tokens, strict=True))


def _request(
    audio: np.ndarray,
    base_url: str,
    model: str,
    api_key: str,
    language: str | None,
    prompt: str | None,
    response_format: str,
    extra: list[tuple[str, str]] | None = None,
) -> dict:
    fields = [("model", model), ("response_format", response_format), *(extra or [])]
    if language:
        fields.append(("language", language))
    if prompt:
        fields.append(("prompt", prompt))
    body, content_type = build_multipart(fields, to_wav_bytes(audio))

    url = base_url.rstrip("/") + "/audio/transcriptions"
    request = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": content_type,
            "User-Agent": f"VibeScribe/{__version__}",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_for(audio)) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        retry = exc.code in (408, 429) or exc.code >= 500
        raise CloudError(_http_error_message(exc), retryable=retry) from exc
    except urllib.error.URLError as exc:
        host = urlparse(base_url).netloc or base_url
        raise CloudError(f"Couldn't reach {host}: {exc.reason}", retryable=True) from exc
    except TimeoutError as exc:
        raise CloudError(f"Transcription request failed: {exc}", retryable=True) from exc
    except ValueError as exc:
        raise CloudError(f"Transcription request failed: {exc}") from exc
    if not isinstance(data, dict):
        raise CloudError("The API response didn't include any text")
    return data


def timeout_for(audio: np.ndarray, rate: int = 16_000) -> float:
    """Seconds to wait: a minute, plus more for long recordings such as calls."""
    return TIMEOUT_SECONDS + audio.size / rate / 10


def _http_error_message(exc: urllib.error.HTTPError) -> str:
    detail = ""
    try:
        payload = json.loads(exc.read().decode("utf-8"))
        error = payload.get("error", payload)
        detail = error.get("message", "") if isinstance(error, dict) else str(error)
    except Exception:
        pass
    if exc.code == 401:
        return "The API key was rejected (401). Check it in Settings."
    if exc.code == 429:
        return "Rate limited or out of credits (429). " + detail
    return f"API error {exc.code}: {detail or exc.reason}".strip()
