# SPDX-License-Identifier: MIT
"""API key on study-manifest requests: sent only to https://data.singlet.bio and only for manifests; the daily study limit (429) and
a bad key (401) surface as clear errors. The HTTP connection is faked, no network."""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

try:
    import singlet  # noqa: F401
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "python"))

import importlib  # noqa: E402

find = importlib.import_module("singlet.find")
from singlet.s1 import transport as T  # noqa: E402


class _Resp:
    def __init__(self, status, body=b"{}", headers=None):
        self.status = status
        self._body = body
        self._h = {"Content-Length": str(len(body)), **(headers or {})}

    def getheader(self, k, d=None):
        return self._h.get(k, d)

    def getheaders(self):
        return list(self._h.items())

    def read(self, n=None):
        b, self._body = self._body, b""
        return b

    def readinto(self, buf):
        b, self._body = self._body, b""
        buf[: len(b)] = b
        return len(b)


def _fake(monkeypatch, responder):
    sent = []

    class Conn:
        sock = None

        def __init__(self, netloc, **kw):
            self.netloc = netloc

        def request(self, method, path, headers=None):
            sent.append((self.netloc, path, dict(headers or {})))

        def getresponse(self):
            return responder(len(sent))

        def close(self):
            pass

    monkeypatch.setattr(T, "_HTTPSConnection", Conn)
    return sent


@pytest.fixture(autouse=True)
def _no_key(monkeypatch, tmp_path):
    monkeypatch.delenv("SINGLET_API_KEY", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    find.set_api_key(None)
    yield
    find.set_api_key(None)


def _ok(_n):
    return _Resp(200, b"{}")


def test_header_only_with_a_key_and_only_for_manifests_on_the_data_host(monkeypatch):
    sent = _fake(monkeypatch, _ok)
    t = T.HttpTransport("https://data.singlet.bio", retries=0)
    t.get("s1/m/GSE1.json", None, kind="manifest")
    assert "Authorization" not in sent[-1][2]  # no key configured
    find.set_api_key("sk_test_123")
    t.get("s1/m/GSE1.json", None, kind="manifest")
    assert sent[-1][2]["Authorization"] == "Bearer sk_test_123"
    t.get("s1/s/GSM1/abc.s1", None, kind="range")  # a sample object: no key
    assert "Authorization" not in sent[-1][2]
    other = T.HttpTransport("https://example.org", retries=0)
    other.get("s1/m/GSE1.json", None, kind="manifest")  # another host: no key
    assert "Authorization" not in sent[-1][2]


def test_key_from_environment(monkeypatch):
    sent = _fake(monkeypatch, _ok)
    monkeypatch.setenv("SINGLET_API_KEY", "sk_env")
    T.HttpTransport("https://data.singlet.bio", retries=0).get(
        "s1/m/GSE1.json", None, kind="manifest"
    )
    assert sent[-1][2]["Authorization"] == "Bearer sk_env"


def test_helper_refuses_plain_http_and_lookalike_hosts():
    find.set_api_key("sk_x")
    assert T.manifest_auth_headers("https", "data.singlet.bio", "manifest")
    assert not T.manifest_auth_headers("http", "data.singlet.bio", "manifest")
    assert not T.manifest_auth_headers("https", "data.singlet.bio.evil.com", "manifest")
    assert not T.manifest_auth_headers("https", "data.singlet.bio", "range")


def test_study_limit_message_is_surfaced_without_retrying(monkeypatch):
    body = json.dumps(
        {
            "error": "study_limit",
            "message": "You have opened 100 studies today.",
            "signed_in": False,
            "studies_today": 100,
            "resets_at": "2026-12-20T00:00:00Z",
        }
    ).encode()
    sent = _fake(monkeypatch, lambda n: _Resp(429, body, {"Retry-After": "3600"}))
    monkeypatch.setattr("time.sleep", lambda *_: None)
    with pytest.raises(T.StudyLimitError, match="opened 100 studies today"):
        T.HttpTransport("https://data.singlet.bio").get("s1/m/GSE1.json", None, kind="manifest")
    assert len(sent) == 1


def test_bad_key_is_a_clear_error(monkeypatch):
    body = json.dumps({"error": "bad_key", "message": "Unknown key."}).encode()
    _fake(monkeypatch, lambda n: _Resp(401, body))
    find.set_api_key("sk_bad")
    with pytest.raises(T.InvalidKeyError, match="API key is invalid"):
        T.HttpTransport("https://data.singlet.bio").get("s1/m/GSE1.json", None, kind="manifest")
