import io
import json
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from vibescribe import cloud


@pytest.fixture
def server():
    """A local stand-in for an OpenAI-compatible transcription endpoint."""
    received = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = self.rfile.read(int(self.headers["Content-Length"]))
            received.update(
                path=self.path,
                auth=self.headers["Authorization"],
                content_type=self.headers["Content-Type"],
                body=body,
            )
            if self.headers["Authorization"] == "Bearer bad":
                self.send_response(401)
                payload = {"error": {"message": "Invalid API key"}}
            else:
                self.send_response(200)
                payload = {"text": " hello world "}
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode())

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1", received
    httpd.shutdown()


def test_transcribe_sends_openai_style_request(server):
    base_url, received = server
    text = cloud.transcribe(
        np.zeros(16_000, dtype=np.float32),
        base_url,
        "whisper-1",
        "sk-test",
        language="en",
        prompt="PostgreSQL",
    )
    assert text == "hello world"
    assert received["path"] == "/v1/audio/transcriptions"
    assert received["auth"] == "Bearer sk-test"
    assert received["content_type"].startswith("multipart/form-data; boundary=")
    body = received["body"]
    for part in (
        b'name="model"',
        b"whisper-1",
        b'name="language"',
        b'name="prompt"',
        b"PostgreSQL",
        b'filename="audio.wav"',
        b"RIFF",
    ):
        assert part in body


def test_bad_key_gives_clear_error(server):
    base_url, _ = server
    with pytest.raises(cloud.CloudError, match="rejected"):
        cloud.transcribe(np.zeros(16_000, dtype=np.float32), base_url, "m", "bad")


def test_unreachable_host():
    with pytest.raises(cloud.CloudError, match="Couldn't reach"):
        cloud.transcribe(np.zeros(1600, dtype=np.float32), "http://127.0.0.1:9/v1", "m", "k")


def test_http_error_message_includes_detail():
    exc = urllib.error.HTTPError(
        "u", 500, "Server Error", {}, io.BytesIO(b'{"error": {"message": "boom"}}')
    )
    assert cloud._http_error_message(exc) == "API error 500: boom"


def test_key_account_is_per_host():
    assert cloud._key_account("https://api.groq.com/openai/v1") == "api.groq.com"


def test_transcribe_segments_asks_for_timestamps(monkeypatch):
    sent = {}

    def fake_request(audio, base_url, model, api_key, language, prompt, fmt, extra=None):
        sent.update(fmt=fmt, extra=extra)
        return {"text": "Hi there", "segments": [{"start": 0.5, "end": 1.5, "text": " Hi there"}]}

    monkeypatch.setattr(cloud, "_request", fake_request)
    segments = cloud.transcribe_segments(np.zeros(16_000, np.float32), "u", "whisper-1", "k")
    assert segments == [(0.5, 1.5, " Hi there", ())]
    assert sent == {
        "fmt": "verbose_json",
        "extra": [("timestamp_granularities[]", "segment"), ("timestamp_granularities[]", "word")],
    }


def test_words_are_attached_to_their_segments_with_its_spelling():
    data = {
        "text": "Testing, one. Three, four.",
        "segments": [{"start": 0.0, "end": 9.0, "text": " Testing, one. Three, four."}],
        "words": [
            {"word": "testing", "start": 0.0, "end": 0.5},
            {"word": "one", "start": 0.6, "end": 1.0},
            {"word": "three", "start": 7.0, "end": 7.4},
            {"word": "four", "start": 7.5, "end": 8.0},
        ],
    }
    [(_, _, _, words)] = cloud.parse_segments(data)
    assert words == (
        (0.0, 0.5, " Testing,"),
        (0.6, 1.0, " one."),
        (7.0, 7.4, " Three,"),
        (7.5, 8.0, " four."),
    )


def test_words_that_dont_line_up_are_left_out():
    segment = {"start": 0.0, "end": 2.0, "text": " Hello there"}
    words = [{"word": "hello", "start": 0.0, "end": 0.5}]  # one word missing
    assert cloud.parse_segments({"text": "x", "segments": [segment], "words": words}) == [
        (0.0, 2.0, " Hello there", ())
    ]
    bad = {"text": "x", "segments": [segment], "words": [{"word": "hi"}]}
    assert cloud.parse_segments(bad) == [(0.0, 2.0, " Hello there", ())]


def test_multipart_can_repeat_a_field():
    body, _ = cloud.build_multipart([("a", "1"), ("a", "2")], b"")
    assert body.count(b'name="a"') == 2


def test_missing_segments_give_a_clear_error():
    with pytest.raises(cloud.CloudError, match="didn't return timestamps"):
        cloud.parse_segments({"text": "words but no timestamps"}, "gpt-4o-transcribe")
    with pytest.raises(cloud.CloudError, match="without timestamps"):
        cloud.parse_segments({"segments": [{"text": "no times"}]})
    # Words with an empty segment list can't be placed in time either.
    with pytest.raises(cloud.CloudError, match="didn't return timestamps"):
        cloud.parse_segments({"text": "words", "segments": []})
    # Silence comes back as empty text and no segments: not an error.
    assert cloud.parse_segments({"text": ""}) == []
    assert cloud.parse_segments({"text": " ", "segments": []}) == []


def test_verbose_json_against_a_server(server):
    base_url, received = server
    # The stand-in server returns plain json without segments.
    with pytest.raises(cloud.CloudError, match="timestamps"):
        cloud.transcribe_segments(np.zeros(16_000, np.float32), base_url, "m", "k")
    assert b"verbose_json" in received["body"]
    assert received["body"].count(b"timestamp_granularities[]") == 2


def test_timeout_grows_with_length():
    assert cloud.timeout_for(np.zeros(16_000, np.float32)) == pytest.approx(60.1)
    assert cloud.timeout_for(np.zeros(16_000 * 600, np.float32)) == pytest.approx(120)
