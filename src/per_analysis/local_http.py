"""Guarded stdlib HTTP base for the local review / explorer servers (spec §4.4).

Every request passes a Host allow-list (DNS-rebinding guard); every POST must also be JSON,
carry an allowed Origin (when it has one), the per-process session token and a sane length.
The token is injected into served pages together with a fetch shim, so pages that only call
``fetch(url, {method: "POST"})`` keep working. Files are served with byte ranges.
"""
from __future__ import annotations

import hmac
import html as _html
import json
import mimetypes
import re
import secrets
import sys
import traceback
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import NamedTuple
from urllib.parse import parse_qs, unquote, urlsplit

MAX_BODY_BYTES = 65_536
TOKEN_HEADER = "X-Session-Token"
CHUNK = 256 * 1024
CSP = ("default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
       "img-src 'self' data:; media-src 'self'; connect-src 'self'; base-uri 'none'; "
       "form-action 'self'; frame-ancestors 'none'")

TOKEN_SHIM_JS = (
    "(function(){var f=window.fetch;window.fetch=function(u,o){o=o||{};"
    "var m=String(o.method||(u&&u.method)||'GET').toUpperCase();"
    "if(m!=='GET'&&m!=='HEAD'){var h=new Headers(o.headers||{});"
    "var t=document.querySelector('meta[name=\"session-token\"]');"
    f"if(t)h.set('{TOKEN_HEADER}',t.content);"
    "o=Object.assign({},o,{headers:h});}return f.call(window,u,o);};})()"
)


class Rejection(NamedTuple):
    status: int
    reason: str


def new_token() -> str:
    return secrets.token_urlsafe(32)


def allowed_hosts(port: int, host: str | None = None) -> frozenset[str]:
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    if host:
        hosts.add(f"{host}:{port}".lower())
    return frozenset(hosts)


@dataclass(frozen=True)
class Guard:
    port: int
    host: str | None = None
    token: str = field(default_factory=new_token)

    @property
    def hosts(self) -> frozenset[str]:
        return allowed_hosts(self.port, self.host)

    def check_host(self, headers) -> Rejection | None:
        h = headers.get("Host")
        if h is None or h.strip().lower() not in self.hosts:
            return Rejection(403, "host not allowed")
        return None

    def check_post(self, headers) -> Rejection | None:
        rej = self.check_host(headers)
        if rej:
            return rej
        ctype = (headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != "application/json":
            return Rejection(415, "content type must be application/json")
        origin = headers.get("Origin")
        if origin is not None and origin.strip().lower() not in {f"http://{h}" for h in self.hosts}:
            return Rejection(403, "origin not allowed")
        sent = headers.get(TOKEN_HEADER) or ""
        if not hmac.compare_digest(sent.encode("utf-8", "replace"), self.token.encode("utf-8")):
            return Rejection(403, "bad session token")
        length = headers.get("Content-Length")
        if length is None:
            return Rejection(411, "content length required")
        if not re.fullmatch(r"\d+", length.strip()):
            return Rejection(400, "bad content length")
        if int(length) > MAX_BODY_BYTES:
            return Rejection(413, "body too large")
        return None


def safe_join(root: Path, url_path: str) -> Path | None:
    """Resolve ``url_path`` under ``root`` (following symlinks); None if it leaves the root."""
    try:
        root_r = Path(root).resolve()
        target = (root_r / unquote(url_path).lstrip("/")).resolve()
    except (ValueError, OSError):
        return None
    if target == root_r or root_r in target.parents:
        return target
    return None


_HEAD_RE = re.compile(rb"<head\b[^>]*>", re.IGNORECASE)


def inject_token(page: bytes, token: str) -> bytes:
    tag = (f'<meta name="session-token" content="{_html.escape(token, quote=True)}">'
           f"<script>{TOKEN_SHIM_JS}</script>").encode("utf-8")
    m = _HEAD_RE.search(page)
    if m is None:
        return tag + page
    return page[:m.end()] + tag + page[m.end():]


def parse_range(header: str | None, size: int) -> tuple[int, int] | None:
    if not header or not header.strip().lower().startswith("bytes="):
        return None
    if size <= 0:
        raise ValueError("empty file")
    first = header.strip()[6:].split(",")[0].strip()
    m = re.fullmatch(r"(\d*)-(\d*)", first)
    if not m or (m.group(1) == "" and m.group(2) == ""):
        raise ValueError("bad range")
    a, b = m.group(1), m.group(2)
    if a == "":
        n = int(b)
        if n == 0:
            raise ValueError("empty range")
        return max(size - n, 0), size - 1
    start = int(a)
    end = size - 1 if b == "" else min(int(b), size - 1)
    if start >= size or start > end:
        raise ValueError("unsatisfiable range")
    return start, end


class HTTPError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


class GuardedServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, handler):
        super().__init__(address, handler)
        self.guard = Guard(port=self.server_address[1], host=address[0])


class GuardedHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    # -- subclass hooks ---------------------------------------------------------------
    def route_get(self, path: str, query: dict) -> None:
        raise HTTPError(404, "not found")

    def route_post(self, path: str, body: dict) -> None:
        raise HTTPError(404, "not found")

    def log_message(self, *args, **kwargs):  # silent
        pass

    # -- dispatch (subclasses never override do_*) ------------------------------------
    def do_GET(self):
        self._dispatch("GET")

    def do_HEAD(self):
        self._dispatch("HEAD")

    def do_POST(self):
        self._dispatch("POST")

    def _dispatch(self, method: str) -> None:
        try:
            try:
                guard = self.server.guard
                rej = guard.check_host(self.headers)
                if rej is None and method == "POST":
                    rej = guard.check_post(self.headers)
                if rej is not None:
                    self._reject(method, rej)
                    return
                parts = urlsplit(self.path)
                if method == "POST":
                    raw = self.rfile.read(int(self.headers["Content-Length"]))
                    try:
                        body = json.loads(raw.decode("utf-8"))
                    except (ValueError, UnicodeDecodeError):
                        body = None
                    if not isinstance(body, dict):
                        raise HTTPError(400, "body must be a JSON object")
                    self.route_post(parts.path, body)
                else:
                    self.route_get(parts.path, parse_qs(parts.query, keep_blank_values=True))
            except (BrokenPipeError, ConnectionResetError):
                raise
            except HTTPError as e:
                self.send_json(e.status, {"error": e.message})
            except Exception:
                traceback.print_exc(file=sys.stderr)
                self.send_json(500, {"error": "internal error"})
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _reject(self, method: str, rej: Rejection) -> None:
        if method == "POST":  # drain a small body so the client still reads our answer
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if 0 < n <= MAX_BODY_BYTES:
                    self.rfile.read(n)
            except (ValueError, OSError):
                pass
        self.close_connection = True
        self.send_json(rej.status, {"error": rej.reason})

    # -- senders ----------------------------------------------------------------------
    def _headers(self, status: int, ctype: str, length: int, extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(length))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()

    def _send_bytes(self, status: int, ctype: str, data: bytes, extra: dict | None = None) -> None:
        self._headers(status, ctype, len(data), extra)
        if self.command != "HEAD":
            self.wfile.write(data)

    def send_json(self, status: int, obj) -> None:
        data = json.dumps(obj, allow_nan=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", data, {"Cache-Control": "no-store"})

    def send_html(self, page: bytes) -> None:
        data = inject_token(page, self.server.guard.token)
        self._send_bytes(200, "text/html; charset=utf-8", data,
                         {"Content-Security-Policy": CSP, "Cache-Control": "no-store"})

    def send_file(self, path: Path, ctype: str | None = None) -> None:
        path = Path(path)
        size = path.stat().st_size
        ctype = ctype or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        try:
            rng = parse_range(self.headers.get("Range"), size)
        except ValueError:
            self._send_bytes(416, "application/json; charset=utf-8", b'{"error": "range not satisfiable"}',
                             {"Content-Range": f"bytes */{size}"})
            return
        if rng is None:
            start, end, status, extra = 0, size - 1, 200, {"Accept-Ranges": "bytes"}
        else:
            start, end = rng
            status = 206
            extra = {"Accept-Ranges": "bytes", "Content-Range": f"bytes {start}-{end}/{size}"}
        length = end - start + 1 if size else 0
        self._headers(status, ctype, length, extra)
        if self.command == "HEAD" or not length:
            return
        with open(path, "rb") as fh:
            fh.seek(start)
            left = length
            while left > 0:
                chunk = fh.read(min(CHUNK, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)
