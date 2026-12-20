# SPDX-License-Identifier: MIT
"""Byte transports for the .s1 client: ranged HTTP GET with persistent connections, retries and response checks, and a local
directory that mimics the server layout (for tests, mirrors and offline use).

A transport is addressed by *keys* (``s1/m/GSE145370.json``, ``s1/s/GSM.../<d>.s1``) relative to a base:

* ``https://data.singlet.bio`` (default) or any ``http(s)://`` URL;
* a directory path or ``file://`` URL whose layout is the server's.

Every ranged read is checked: ``Content-Range: bytes a-b/TOTAL`` equal to the request and (when the caller knows it, and for
immutable objects it always does) to the expected object size, body length equal to the range. The status is 206, or 200 when the
response still carries that exact ``Content-Range`` (``rclone serve s3`` answers so); a 200 without it is the whole object, accepted
only when the request asked for all of it, so a server that ignores ``Range`` is refused. ``data.singlet.bio`` answers 403 to the
default Python-urllib User-Agent, so every request carries ``User-Agent: singlet-client/2``.

Concurrency.  Every range of a sample object is addressable on its own, and over HTTP each request mostly waits one round trip
(20-100 ms to the first byte on R2 or S3), so readers send independent ranges together. ``io_threads`` (see :func:`io_threads`)
is the number of requests one read keeps in flight: ``"auto"`` is 1 for a local directory and 8 over HTTP, 1 sends them one at a
time. It is a budget of waiting, separate from the decode ``threads`` (CPU). Whatever the readers ask for, one process has at most
``$SINGLET_MAX_CONNECTIONS`` (default 16) HTTP requests in flight; requests sent together run on one shared pool of that many
threads, so the kept-alive connections are bounded too.
"""

from __future__ import annotations

import http.client
import json
import os
import random
import re
import socket
import ssl
import threading
import time
import urllib.parse
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, List, Mapping, Optional, Sequence, Union

USER_AGENT = "singlet-client/2 (+https://singlet.bio)"
DEFAULT_BASE = "https://data.singlet.bio"
_CONTENT_RANGE = re.compile(r"^bytes (\d+)-(\d+)/(\d+|\*)$")
_RETRY_STATUS = {429, 500, 502, 503, 504}
IO_THREADS_HTTP = 8  # io_threads="auto" over HTTP
MAX_CONNECTIONS = (
    16  # requests in flight per process, unless $SINGLET_MAX_CONNECTIONS says otherwise
)


def _rcvbuf() -> int:
    """Receive buffer for data connections: 4 MiB on Windows, where a socket keeps its 64 KiB default and one connection then
    reads about 2 MB/s at a 30 ms round trip (24-30 MB/s with 4 MiB, measured against data.singlet.bio); 0 (the system's
    autotuning, which a fixed size would switch off) elsewhere. ``SINGLET_RCVBUF`` (bytes, 0 = system) overrides."""
    v = os.environ.get("SINGLET_RCVBUF")
    if v is not None and v.strip():
        return max(0, int(v))
    return 4 << 20 if os.name == "nt" else 0


def _tune(sock) -> None:
    n = _rcvbuf()
    if n and sock is not None:
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, n)
        except OSError:  # pragma: no cover - a platform that refuses the size keeps its own
            pass


class _HTTPSConnection(http.client.HTTPSConnection):
    def connect(self):
        super().connect()
        _tune(self.sock)


class _HTTPConnection(http.client.HTTPConnection):
    def connect(self):
        super().connect()
        _tune(self.sock)


class TransportError(RuntimeError):
    """A request failed (network, HTTP status, or a response that does not match the request)."""


class NotFound(TransportError):
    """HTTP 404 / missing local file."""


class IntegrityError(TransportError):
    """The server returned bytes that cannot be the requested object (wrong total size, wrong range, short body)."""


class ShortBody(IntegrityError):
    """A body that ended before its declared length (a connection dropped mid-read). Transient: the request is retried."""


@dataclass
class Response:
    status: int
    headers: dict
    body: object = b""  # bytes / bytearray / memoryview
    total: Optional[int] = None  # object size from Content-Range / Content-Length
    etag: Optional[str] = None


_STATS_LOCK = threading.Lock()


DATA_HOST = "data.singlet.bio"


def manifest_auth_headers(scheme: str, host: str, kind: str) -> dict:
    """``{Authorization: Bearer <key>}`` for a study-manifest GET (``kind="manifest"``) to https://data.singlet.bio when an API key is
    configured (``singlet.set_api_key``, ``$SINGLET_API_KEY`` or ``~/.singlet/api_key``), else ``{}``. Never sent to another host,
    over plain http, or on sample-object requests."""
    if kind != "manifest" or scheme != "https" or (host or "").lower() != DATA_HOST:
        return {}
    from singlet.find import _api_key

    key = _api_key()
    return {"Authorization": f"Bearer {key}"} if key else {}


class StudyLimitError(RuntimeError):
    """data.singlet.bio answered HTTP 429 ``study_limit``: the daily limit of opened studies is used up."""


class InvalidKeyError(RuntimeError):
    """data.singlet.bio answered HTTP 401 ``bad_key``: the configured API key is not valid."""


def _json_error(body: bytes) -> dict:
    try:
        d = json.loads(bytes(body).decode("utf-8", "replace"))
    except ValueError:
        return {}
    return d if isinstance(d, dict) else {}


def _raise_for_limit(status: int, body: bytes, hdr: Mapping[str, str], url: str) -> None:
    """Raise the clear error for a ``study_limit`` 429 or a ``bad_key`` 401 (a manifest request); other statuses fall through."""
    d = _json_error(body)
    msg = str(d.get("message") or "")
    if status == 429 and d.get("error") == "study_limit":
        retry = hdr.get("retry-after")
        extra = f" (retry after {retry} s)" if retry else ""
        raise StudyLimitError(
            (msg or "daily study limit reached")
            + extra
            + ". An API key from https://singlet.bio/account raises the limit; set $SINGLET_API_KEY."
        )
    if status == 401 and d.get("error") == "bad_key":
        raise InvalidKeyError(
            f"the API key is invalid: {msg or 'rejected by ' + url}. Check $SINGLET_API_KEY, ~/.singlet/api_key or "
            "singlet.set_api_key(); create a key at https://singlet.bio/account."
        )


@dataclass
class Stats:
    requests: int = 0
    bytes: int = 0
    retries: int = 0
    by_kind: dict = field(default_factory=dict)

    def add(self, kind: str, nbytes: int) -> None:
        with _STATS_LOCK:  # requests finish on several threads at once
            self._add(kind, nbytes)

    def _add(self, kind: str, nbytes: int) -> None:
        self.requests += 1
        self.bytes += nbytes
        k = self.by_kind.setdefault(kind, [0, 0])
        k[0] += 1
        k[1] += nbytes


def data_base() -> str:
    """Base URL (or directory) of the data host: ``$SINGLET_DATA_BASE`` (default ``https://data.singlet.bio``).

    A value ending in ``/data`` (the form the R client documents) is accepted and stripped."""
    base = os.environ.get("SINGLET_DATA_BASE", "").strip() or DEFAULT_BASE
    base = base.rstrip("/")
    if base.endswith("/data"):
        base = base[: -len("/data")]
    return base


def make_transport(base: Optional[str] = None, **kw) -> "Transport":
    base = (base or data_base()).strip()
    if re.match(r"^https?://", base, re.I):
        return HttpTransport(base, **kw)
    if base.lower().startswith("file://"):
        p = urllib.parse.unquote(urllib.parse.urlsplit(base).path)
        if re.match(r"^/[A-Za-z]:", p):  # file:///C:/x
            p = p[1:]
        return DirTransport(p)
    return DirTransport(base)


# ============================================================================================================== concurrency
def max_connections() -> int:
    """HTTP requests one process keeps in flight at most: ``$SINGLET_MAX_CONNECTIONS`` (default 16, at least 1)."""
    v = os.environ.get("SINGLET_MAX_CONNECTIONS", "").strip()
    return max(1, int(v)) if v else MAX_CONNECTIONS


_IO_LOCK = threading.Lock()
_IO_SLOTS: Optional[threading.BoundedSemaphore] = None
_IO_POOL: Optional[ThreadPoolExecutor] = None


def _slots() -> threading.BoundedSemaphore:
    global _IO_SLOTS
    s = _IO_SLOTS
    if s is None:
        with _IO_LOCK:
            if _IO_SLOTS is None:
                _IO_SLOTS = threading.BoundedSemaphore(max_connections())
            s = _IO_SLOTS
    return s


def _io_pool() -> ThreadPoolExecutor:
    """The process-wide pool that runs requests sent together (as many threads as :func:`max_connections`)."""
    global _IO_POOL
    p = _IO_POOL
    if p is None:
        with _IO_LOCK:
            if _IO_POOL is None:
                _IO_POOL = ThreadPoolExecutor(max_connections(), thread_name_prefix="singlet-io")
            p = _IO_POOL
    return p


def _reset_after_fork() -> (
    None
):  # a forked DataLoader worker inherits neither the pool's threads nor the parent's slot count
    global _IO_SLOTS, _IO_POOL
    _IO_SLOTS = _IO_POOL = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)


def io_threads(value: Union[int, str, None], transport: "Transport") -> int:
    """Requests in flight for one read: ``"auto"`` (or None) is 1 for a local directory and 8 over HTTP; a number is used as given
    (at least 1; 1 sends requests one at a time)."""
    if value is None or value == "auto":
        return 1 if transport.is_local() else IO_THREADS_HTTP
    if isinstance(value, IOBudget):
        return value.n
    n = int(value)
    if n < 1:
        raise ValueError("io_threads must be 'auto' or at least 1")
    return n


class IOBudget:
    """At most ``n`` requests of one read in flight at once, shared by every thread of that read (samples and chunk ranges alike).

    ``map(fn, items)`` runs ``fn`` on every item, ``n`` at a time on the process-wide pool (in the calling thread when ``n == 1``
    or there is one item), and returns the results in order. ``call(fn, *args)`` runs one request in the calling thread inside the
    budget. ``fn`` must be a leaf (a request), never something that itself waits on the pool."""

    def __init__(self, n: int):
        self.n = max(1, int(n))
        self._sem = threading.BoundedSemaphore(self.n)

    def call(self, fn: Callable, *args, **kw):
        with self._sem:
            return fn(*args, **kw)

    def submit(self, fn: Callable, *args, **kw) -> Future:
        self._sem.acquire()  # the submitting thread waits for a free slot; the slot is held until the request is done
        try:
            f = _io_pool().submit(fn, *args, **kw)
        except BaseException:
            self._sem.release()
            raise
        f.add_done_callback(lambda _f: self._sem.release())
        return f

    def map(self, fn: Callable, items: Sequence[Any]) -> List[Any]:
        items = list(items)
        if self.n == 1 or len(items) <= 1:
            return [self.call(fn, x) for x in items]
        futs = [self.submit(fn, x) for x in items]
        return [f.result() for f in futs]


class Transport:
    """Interface: ``get(key, rng=None, ...)`` -> :class:`Response`."""

    stats: Stats
    base: str

    def get(
        self,
        key: str,
        rng: Optional[tuple] = None,
        *,
        expect_total: Optional[int] = None,
        if_none_match: Optional[str] = None,
        kind: str = "range",
    ) -> Response:  # pragma: no cover - interface
        raise NotImplementedError

    def url(self, key: str) -> str:
        return f"{self.base}/{key.lstrip('/')}"

    def is_local(self) -> bool:
        return False


# ============================================================================================================== local directory
class DirTransport(Transport):
    """Serve keys from a directory laid out like the server (``<root>/s1/m/GSE.json``, ``<root>/s1/s/GSM/<d>.s1``)."""

    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        self.base = self.root
        self.stats = Stats()

    def is_local(self) -> bool:
        return True

    def path(self, key: str) -> str:
        p = os.path.normpath(os.path.join(self.root, *key.lstrip("/").split("/")))
        if os.path.commonpath([p, self.root]) != self.root:
            raise TransportError(f"key escapes the data directory: {key!r}")
        return p

    def get(self, key, rng=None, *, expect_total=None, if_none_match=None, kind="range"):
        p = self.path(key)
        try:
            size = os.path.getsize(p)
        except OSError as e:
            raise NotFound(f"{p}: not found") from e
        if expect_total is not None and size != expect_total:
            raise IntegrityError(f"{key}: object is {size} bytes, expected {expect_total}")
        etag = f'"{size}-{int(os.path.getmtime(p) * 1000)}"'
        if if_none_match is not None and rng is None and if_none_match == etag:
            self.stats.add(kind, 0)
            return Response(304, {}, b"", size, etag)
        if rng is None:
            a, b = 0, size - 1
        else:
            a, b = rng
            if a < 0 or b < a or b >= size:
                raise IntegrityError(f"{key}: range {a}-{b} outside the {size}-byte object")
        n = b - a + 1
        buf = bytearray(n)
        with open(p, "rb") as fh:
            fh.seek(a)
            got = fh.readinto(buf) if n else 0
        if got != n:
            raise IntegrityError(f"{key}: short read ({got} of {n} bytes)")
        self.stats.add(kind, n)
        return Response(206 if rng is not None else 200, {}, buf, size, etag)


# ============================================================================================================== HTTP
class HttpTransport(Transport):
    """Persistent-connection HTTP client (one connection per thread), with retries and response validation."""

    def __init__(
        self,
        base: str,
        *,
        timeout: float = 60.0,
        retries: int = 4,
        user_agent: str = USER_AGENT,
        max_redirects: int = 3,
    ):
        u = urllib.parse.urlsplit(base)
        self.scheme = u.scheme.lower()
        self.netloc = u.netloc
        self.prefix = u.path.rstrip("/")
        self.base = base.rstrip("/")
        self.timeout = timeout
        self.retries = retries
        self.user_agent = user_agent
        self.max_redirects = max_redirects
        self.stats = Stats()
        self._tls = threading.local()
        self._lock = threading.Lock()
        self._ctx = ssl.create_default_context() if self.scheme == "https" else None

    # ------------------------------------------------------------------ connections
    def _conn(self, netloc: str, scheme: str):
        cache = getattr(self._tls, "conns", None)
        if cache is None:
            cache = self._tls.conns = {}
        c = cache.get((scheme, netloc))
        if c is None:
            if scheme == "https":
                c = _HTTPSConnection(netloc, timeout=self.timeout, context=self._ctx)
            else:
                c = _HTTPConnection(netloc, timeout=self.timeout)
            cache[(scheme, netloc)] = c
        return c

    def _drop(self, netloc: str, scheme: str) -> None:
        cache = getattr(self._tls, "conns", None)
        if cache:
            c = cache.pop((scheme, netloc), None)
            if c is not None:
                try:
                    c.close()
                except Exception:  # noqa: BLE001
                    pass

    def close(self) -> None:
        cache = getattr(self._tls, "conns", None) or {}
        for c in cache.values():
            try:
                c.close()
            except Exception:  # noqa: BLE001
                pass
        self._tls.conns = {}

    # ------------------------------------------------------------------ requests
    def get(self, key, rng=None, *, expect_total=None, if_none_match=None, kind="range"):
        path = f"{self.prefix}/{urllib.parse.quote(key.lstrip('/'), safe='/')}"
        headers = {
            "User-Agent": self.user_agent,
            "Accept-Encoding": "identity",
            "Connection": "keep-alive",
        }
        if rng is not None:
            headers["Range"] = f"bytes={rng[0]}-{rng[1]}"
        if if_none_match:
            headers["If-None-Match"] = if_none_match
        scheme, netloc = self.scheme, self.netloc
        last: Optional[BaseException] = None
        redirects = 0
        attempt = 0
        stale_ok = True  # one free retry when a kept-alive connection was closed by the server
        slots = _slots()
        while attempt <= self.retries:
            headers.pop("Authorization", None)
            headers.update(
                manifest_auth_headers(scheme, netloc, kind)
            )  # the API key: manifests on data.singlet.bio only
            conn = self._conn(netloc, scheme)
            reused = conn.sock is not None
            try:
                with (
                    slots
                ):  # the per-process cap on requests in flight (not held during a retry's back-off)
                    conn.request("GET", path, headers=headers)
                    resp = conn.getresponse()
                    status = resp.status
                    if status in (301, 302, 307, 308) and redirects < self.max_redirects:
                        loc = resp.getheader("Location") or ""
                        resp.read()
                        nu = urllib.parse.urlsplit(
                            urllib.parse.urljoin(f"{scheme}://{netloc}{path}", loc)
                        )
                        if nu.scheme not in ("http", "https") or (
                            self.scheme == "https" and nu.scheme != "https"
                        ):
                            raise TransportError(f"refusing redirect to {loc!r}")
                        scheme, netloc, path = (
                            nu.scheme,
                            nu.netloc,
                            nu.path + (("?" + nu.query) if nu.query else ""),
                        )
                        redirects += 1
                        continue
                    hdr = {k.lower(): v for k, v in resp.getheaders()}
                    if kind == "manifest" and status in (401, 429):
                        _raise_for_limit(status, resp.read(), hdr, self.url(key))
                    if status in _RETRY_STATUS:
                        resp.read()
                        last = TransportError(f"HTTP {status} for {key}")
                        delay = self._retry_after(hdr, attempt)
                        self._drop(netloc, scheme)
                    else:
                        r = self._finish(resp, status, hdr, key, rng, expect_total, kind)
                        if hdr.get("connection", "").lower() == "close":
                            self._drop(netloc, scheme)
                        return r
            except ShortBody as e:
                # a connection dropped mid-body: the bytes are content-addressed and checked, so ask again
                last = e
                self._drop(netloc, scheme)
                delay = min(8.0, 0.5 * (2**attempt)) * (0.75 + 0.5 * random.random())
            except (OSError, http.client.HTTPException, socket.timeout) as e:
                last = e
                self._drop(netloc, scheme)
                if (
                    reused
                    and stale_ok
                    and isinstance(
                        e,
                        (
                            http.client.RemoteDisconnected,
                            ConnectionResetError,
                            BrokenPipeError,
                            ConnectionAbortedError,
                        ),
                    )
                ):
                    stale_ok = False
                    continue
                delay = min(8.0, 0.5 * (2**attempt)) * (0.75 + 0.5 * random.random())
            attempt += 1
            if attempt <= self.retries:
                with self._lock:
                    self.stats.retries += 1
                time.sleep(delay)
        if isinstance(last, ShortBody):
            raise last
        raise TransportError(
            f"GET {self.url(key)} failed after {self.retries + 1} attempts: {last}"
        )

    @staticmethod
    def _retry_after(hdr: Mapping[str, str], attempt: int) -> float:
        ra = hdr.get("retry-after")
        if ra and ra.isdigit():
            return min(30.0, float(ra))
        return min(8.0, 0.5 * (2**attempt)) * (0.75 + 0.5 * random.random())

    def _finish(self, resp, status, hdr, key, rng, expect_total, kind) -> Response:
        if status == 304:
            resp.read()
            self.stats.add(kind, 0)
            return Response(304, hdr, b"", None, hdr.get("etag"))
        if status == 404:
            resp.read()
            raise NotFound(f"{self.url(key)}: HTTP 404")
        if status == 403:
            resp.read()
            raise TransportError(
                f"{self.url(key)}: HTTP 403 (the data host rejects this client; check the User-Agent and $SINGLET_DATA_BASE)"
            )
        if status == 416:
            resp.read()
            raise IntegrityError(f"{self.url(key)}: HTTP 416, range {rng} is outside the object")
        if status not in (200, 206):
            resp.read()
            raise TransportError(f"{self.url(key)}: HTTP {status}")
        total: Optional[int] = None
        cr = _CONTENT_RANGE.match(hdr.get("content-range", "")) if status == 200 else None
        if status == 206 or (
            cr and rng is not None and (int(cr.group(1)), int(cr.group(2))) == tuple(rng)
        ):
            # a 206, or a 200 that names exactly the requested slice in Content-Range (rclone serve s3): the same checks
            m = _CONTENT_RANGE.match(hdr.get("content-range", ""))
            if not m or rng is None:
                resp.read()
                raise IntegrityError(
                    f"{self.url(key)}: missing or unexpected Content-Range {hdr.get('content-range')!r}"
                )
            a, b = int(m.group(1)), int(m.group(2))
            total = None if m.group(3) == "*" else int(m.group(3))
            if (a, b) != tuple(rng):
                resp.read()
                raise IntegrityError(
                    f"{self.url(key)}: asked bytes {rng[0]}-{rng[1]}, server sent {a}-{b}"
                )
            if expect_total is not None and total != expect_total:
                resp.read()
                raise IntegrityError(
                    f"{self.url(key)}: object is {total} bytes, expected {expect_total} (stale or replaced object)"
                )
            want = b - a + 1
        else:  # 200 without the requested Content-Range: the whole object
            cl = hdr.get("content-length")
            total = int(cl) if cl and cl.isdigit() else None
            if rng is not None and not (rng[0] == 0 and total is not None and rng[1] >= total - 1):
                resp.read()
                raise IntegrityError(f"{self.url(key)}: server ignored the Range header")
            if expect_total is not None and total is not None and total != expect_total:
                resp.read()
                raise IntegrityError(
                    f"{self.url(key)}: object is {total} bytes, expected {expect_total}"
                )
            want = total
        body = self._read_body(resp, want)
        if want is not None and len(body) != want:
            raise ShortBody(f"{self.url(key)}: body is {len(body)} bytes, expected {want}")
        self.stats.add(kind, len(body))
        return Response(status, hdr, body, total, hdr.get("etag"))

    @staticmethod
    def _read_body(resp, want: Optional[int]):
        if want is None:
            return resp.read()
        buf = bytearray(want)
        mv = memoryview(buf)
        pos = 0
        while pos < want:
            n = resp.readinto(mv[pos:])
            if not n:
                break
            pos += n
        return buf if pos == want else buf[:pos]
