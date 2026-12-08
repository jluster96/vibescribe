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
