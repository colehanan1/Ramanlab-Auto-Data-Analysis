"""Tiny raw HTTP client for the guard tests: sends the request line and headers verbatim."""
from __future__ import annotations

import http.client
import json


def request(port: int, method: str, path: str, *, headers: dict | None = None,
            body=None, timeout: float = 10):
    """Send one request. A header set to None is left out; Host defaults to loopback."""
    hdr = {"Host": f"127.0.0.1:{port}"}
    raw = b""
    if method == "POST":
        hdr["Content-Type"] = "application/json"
        raw = body if isinstance(body, (bytes, bytearray)) else json.dumps(body if body is not None else {}).encode()
        hdr["Content-Length"] = str(len(raw))
    hdr.update(headers or {})
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
        for k, v in hdr.items():
            if v is not None:
                conn.putheader(k, v)
        conn.endheaders(raw if method == "POST" else None)
        resp = conn.getresponse()
        data = b"" if method == "HEAD" else resp.read()
        return resp.status, resp.msg, data
    finally:
        conn.close()
