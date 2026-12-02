"""
The Hugging Face token reaches gated downloads, and only the Hub
(app repo, features/first-start-wizard-offers-sign-civitai-key).

The app sends it beside the Civitai key in the body of
`POST /anymatix/credentials`; it lives in `anymatix_credentials`, in memory
only. Every request the fetcher makes to the Hub carries
`Authorization: Bearer <token>`; the CDN the Hub redirects to never sees it,
and no failure prints it.

The end-to-end case runs a local "Hub" that refuses a request without the
token (as a gated repo does, 401) and redirects to a local "CDN" on another
host name, which records what it was sent.
"""

import http.server
import os
import socketserver
import sys
import tempfile
import threading

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import anymatix_credentials as creds  # noqa: E402

FAKE = "hf_fake_token_for_tests_0123456789"
GATED = "https://huggingface.co/org/gated/resolve/main/model.safetensors"


@pytest.fixture(autouse=True)
def _clean():
    creds.set_huggingface_token("")
    creds.set_civitai_token("")
    yield
    creds.set_huggingface_token("")
    creds.set_civitai_token("")


def test_the_header_is_for_the_hub_only_and_only_with_a_token():
    assert creds.huggingface_auth_headers(GATED) == {}
    creds.set_huggingface_token(f"  {FAKE}\n")
    assert creds.has_huggingface_token()
    assert creds.huggingface_auth_headers(GATED) == {"Authorization": f"Bearer {FAKE}"}
    assert creds.huggingface_auth_headers("https://hf.co/org/gated/resolve/main/x") == {"Authorization": f"Bearer {FAKE}"}
    assert creds.huggingface_auth_headers("https://cdn-lfs.huggingface.co/x") == {"Authorization": f"Bearer {FAKE}"}
    assert creds.huggingface_auth_headers("https://civitai.com/api/download/models/1") == {}
    assert creds.huggingface_auth_headers("https://huggingface.co.evil.example/x") == {}
    assert creds.huggingface_auth_headers("https://cas-bridge.xethub.hf.co.example/x") == {}
    creds.set_huggingface_token(None)
    assert not creds.has_huggingface_token()
    assert creds.huggingface_auth_headers(GATED) == {}


def test_the_civitai_key_and_the_token_are_independent():
    creds.set_huggingface_token(FAKE)
    assert creds.civitai_auth_tail("https://civitai.com/api/download/models/1") is None
    creds.set_civitai_token("civ")
    assert creds.huggingface_auth_headers(GATED) == {"Authorization": f"Bearer {FAKE}"}


def test_a_failure_never_prints_the_token():
    creds.set_huggingface_token(FAKE)
    assert FAKE not in creds.redact_secrets(f"401 Unauthorized: Bearer {FAKE}")

    @creds.secrets_redacted
    def boom():
        raise RuntimeError(f"request failed with header Bearer {FAKE}")

    with pytest.raises(RuntimeError) as info:
        boom()
    assert FAKE not in str(info.value)


class _Threaded(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _serve(handler):
    server = _Threaded(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_a_gated_download_sends_the_token_to_the_hub_and_not_to_the_cdn(monkeypatch):
    fetch = pytest.importorskip("fetch")
    pytest.importorskip("requests")
    blob = os.urandom(200_000)
    seen = {"hub": [], "cdn": []}

    class Cdn(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _answer(self, body):
            seen["cdn"].append(self.headers.get("Authorization"))
            rng = self.headers.get("Range")
            if rng:
                start, _, end = rng.replace("bytes=", "").partition("-")
                start, end = int(start), (int(end) if end else len(blob) - 1)
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(blob)}")
            else:
                start, end = 0, len(blob) - 1
                self.send_response(200)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Content-Disposition", 'attachment; filename="model.safetensors"')
            self.end_headers()
            if body:
                self.wfile.write(blob[start:end + 1])

        def do_GET(self):
            self._answer(True)

        def do_HEAD(self):
            self._answer(False)

    cdn = _serve(Cdn)
    cdn_url = f"http://localhost:{cdn.server_address[1]}/signed/model.safetensors"

    class Hub(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _answer(self):
            auth = self.headers.get("Authorization")
            seen["hub"].append(auth)
            if auth != f"Bearer {FAKE}":
                self.send_response(401)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(302)
            self.send_header("Location", cdn_url)
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_GET = _answer
        do_HEAD = _answer

    hub = _serve(Hub)
    # The local Hub stands for huggingface.co: 127.0.0.1 is "the Hub", localhost "the CDN".
    monkeypatch.setattr(creds, "HUGGINGFACE_HOSTS", ("127.0.0.1",))
    hub_url = f"http://127.0.0.1:{hub.server_address[1]}/org/gated/resolve/main/model.safetensors"
    try:
        with tempfile.TemporaryDirectory() as tmp:
            creds.set_huggingface_token("")
            with pytest.raises(Exception):
                fetch.download_file(url=hub_url, dir=os.path.join(tmp, "without"))
            assert seen["cdn"] == [], "without the token the gated file is never reached"

            seen["hub"].clear()
            creds.set_huggingface_token(FAKE)
            path = fetch.download_file(url=hub_url, dir=os.path.join(tmp, "with"))
            with open(path, "rb") as f:
                assert f.read() == blob
            assert seen["hub"] and all(a == f"Bearer {FAKE}" for a in seen["hub"])
            assert seen["cdn"] and all(a is None for a in seen["cdn"]), "the CDN never sees the token"
    finally:
        hub.shutdown()
        cdn.shutdown()
