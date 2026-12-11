"""Local server for the tuck-review marking page.

Serves the review folder (``tuck_review.html``, ``items/``) on 127.0.0.1 with byte ranges so
the clips can seek, and writes each verdict straight into ``tuck_review.csv``.
"""
from __future__ import annotations

import json
import mimetypes
import os
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd

VERDICTS = ("tuck", "not tuck", "unsure", "")
_LOCK = threading.Lock()


def save_verdict(csv: Path, item: int, verdict: str, comment: str) -> None:
    """Set one item's ``user_verdict`` / ``user_comment`` and rewrite the CSV atomically."""
    if verdict not in VERDICTS:
        raise ValueError(f"verdict must be one of {VERDICTS}, got {verdict!r}")
    csv = Path(csv)
    with _LOCK:
        d = pd.read_csv(csv).astype({"user_verdict": object, "user_comment": object})
        hit = d["item"] == int(item)
        if not hit.any():
            raise ValueError(f"no item {item} in {csv.name}")
        d.loc[hit, "user_verdict"] = verdict or None
        d.loc[hit, "user_comment"] = comment or None
        fd, tmp = tempfile.mkstemp(dir=csv.parent, suffix=".tmp")
        os.close(fd)
        d.to_csv(tmp, index=False)
        os.replace(tmp, csv)


def read_verdicts(csv: Path) -> dict:
    d = pd.read_csv(csv)
    out = {}
    for i, v, c in zip(d["item"], d["user_verdict"], d["user_comment"]):
        if pd.notna(v) or pd.notna(c):
            out[str(int(i))] = {"verdict": "" if pd.isna(v) else str(v), "comment": "" if pd.isna(c) else str(c)}
    return out


def make_server(root: Path, port: int = 8765, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    root = Path(root).resolve()
    csv = root / "tuck_review.csv"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):          # quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str = "text/plain; charset=utf-8", extra=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/api/verdicts":
                return self._send(200, json.dumps(read_verdicts(csv)).encode(), "application/json")
            rel = "tuck_review.html" if path in ("", "/") else path.lstrip("/")
            f = (root / rel).resolve()
            if root not in f.parents and f != root:
                return self._send(403, b"forbidden")
            if not f.is_file():
                return self._send(404, b"not found")
            ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
            size = f.stat().st_size
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                a, _, b = rng[6:].split(",")[0].partition("-")
                start = int(a) if a else max(0, size - int(b))
                end = min(size - 1, int(b)) if (a and b) else size - 1
                if start >= size or start > end:
                    return self._send(416, b"", extra={"Content-Range": f"bytes */{size}"})
                with open(f, "rb") as fh:
                    fh.seek(start)
                    body = fh.read(end - start + 1)
                return self._send(206, body, ctype, {"Content-Range": f"bytes {start}-{end}/{size}",
                                                     "Accept-Ranges": "bytes"})
            return self._send(200, f.read_bytes(), ctype, {"Accept-Ranges": "bytes"})

        do_HEAD = do_GET

        def do_POST(self):
            if self.path != "/api/verdict":
                return self._send(404, b"not found")
            try:
                n = int(self.headers.get("Content-Length", 0))
                msg = json.loads(self.rfile.read(n) or b"{}")
                save_verdict(csv, int(msg["item"]), str(msg.get("verdict", "")), str(msg.get("comment", "")))
            except (ValueError, KeyError, TypeError) as e:
                return self._send(400, str(e).encode())
            return self._send(200, b"ok")

    return ThreadingHTTPServer((host, port), Handler)
