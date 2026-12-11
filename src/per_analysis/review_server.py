"""Local server for the tuck-review marking page.

Serves the review folder (``tuck_review.html``, ``items/``) on 127.0.0.1 with byte ranges so
the clips can seek, and writes each verdict straight into ``tuck_review.csv``.
"""
from __future__ import annotations

import os
import tempfile
import threading
from pathlib import Path

import pandas as pd

from .local_http import GuardedHandler, GuardedServer, HTTPError, safe_join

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


def make_server(root: Path, port: int = 8765, host: str = "127.0.0.1") -> GuardedServer:
    """Guarded server (local_http: Host allow-list, JSON + Origin + token on POST, safe paths)."""
    root = Path(root).resolve()
    csv = root / "tuck_review.csv"

    class ReviewHandler(GuardedHandler):
        def route_get(self, path: str, query: dict) -> None:
            if path == "/api/verdicts":
                return self.send_json(200, read_verdicts(csv))
            if path in ("", "/"):
                page = root / "tuck_review.html"
                if not page.is_file():
                    raise HTTPError(404, "not found")
                return self.send_html(page.read_bytes())
            f = safe_join(root, path)
            if f is None:
                raise HTTPError(403, "forbidden")
            if not f.is_file():
                raise HTTPError(404, "not found")
            if f.suffix.lower() == ".html":
                return self.send_html(f.read_bytes())
            return self.send_file(f)

        def route_post(self, path: str, body: dict) -> None:
            if path != "/api/verdict":
                raise HTTPError(404, "not found")
            try:
                save_verdict(csv, int(body["item"]), str(body.get("verdict", "")), str(body.get("comment", "")))
            except (ValueError, KeyError, TypeError) as e:
                raise HTTPError(400, str(e)) from e
            self.send_json(200, "ok")

    return GuardedServer((host, port), ReviewHandler)
