import json
import re
import threading
import urllib.request

import pandas as pd
import pytest
from _http_client import request

from per_analysis import review_server as rsv


def _csv(tmp_path):
    p = tmp_path / "tuck_review.csv"
    pd.DataFrame(dict(item=[1, 2], group=["clear", "not_tuck"], user_verdict=[None, None],
                      user_comment=[None, None])).to_csv(p, index=False)
    return p


def test_save_verdict_sets_one_row_and_keeps_the_rest(tmp_path):
    p = _csv(tmp_path)
    rsv.save_verdict(p, 2, "not tuck", "glitch, agree")
    d = pd.read_csv(p)
    assert d.loc[1, "user_verdict"] == "not tuck" and d.loc[1, "user_comment"] == "glitch, agree"
    assert pd.isna(d.loc[0, "user_verdict"]) and list(d.columns) == ["item", "group", "user_verdict", "user_comment"]


def test_save_verdict_rejects_unknown_item_or_verdict(tmp_path):
    p = _csv(tmp_path)
    with pytest.raises(ValueError):
        rsv.save_verdict(p, 9, "tuck", "")
    with pytest.raises(ValueError):
        rsv.save_verdict(p, 1, "maybe?", "")


@pytest.fixture
def server(tmp_path):
    _csv(tmp_path)
    (tmp_path / "tuck_review.html").write_text(
        "<!DOCTYPE html><html><head><title>r</title></head><body></body></html>")
    (tmp_path / "items").mkdir()
    (tmp_path / "items" / "c.mp4").write_bytes(bytes(range(100)))
    srv = rsv.make_server(tmp_path, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield tmp_path, f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_server_serves_byte_ranges_so_videos_can_seek(server):
    _, url = server
    req = urllib.request.Request(url + "/items/c.mp4", headers={"Range": "bytes=10-19"})
    with urllib.request.urlopen(req) as r:
        assert r.status == 206 and r.read() == bytes(range(10, 20))
        assert r.headers["Content-Range"] == "bytes 10-19/100"


def test_server_saves_and_returns_verdicts(server):
    root, url = server
    body = json.dumps(dict(item=1, verdict="tuck", comment="clear")).encode()
    req = urllib.request.Request(url + "/api/verdict", data=body, headers={"Content-Type": "application/json",
                                                                     "X-Session-Token": _token(url)})
    with urllib.request.urlopen(req) as r:
        assert r.status == 200
    with urllib.request.urlopen(url + "/api/verdicts") as r:
        got = json.loads(r.read())
    assert got["1"] == {"verdict": "tuck", "comment": "clear"} and "2" not in got
    assert pd.read_csv(root / "tuck_review.csv").loc[0, "user_verdict"] == "tuck"


def test_server_refuses_paths_outside_the_review_folder(server):
    _, url = server
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(url + "/../../etc/passwd")
    assert e.value.code in (403, 404)


def _token(url):
    with urllib.request.urlopen(url + "/") as r:
        return re.search(r'<meta name="session-token" content="([^"]+)">', r.read().decode())[1]


def _port(url):
    return int(url.rsplit(":", 1)[1])


def test_review_page_carries_the_session_token(server):
    _, url = server
    with urllib.request.urlopen(url + "/") as r:
        page = r.read().decode()
    assert len(_token(url)) >= 40 and "<title>r</title>" in page and "X-Session-Token" in page


def test_review_server_rejects_foreign_host(server):
    _, url = server
    assert request(_port(url), "GET", "/api/verdicts", headers={"Host": "evil.example"})[0] == 403


def test_review_server_rejects_post_without_token(server):
    root, url = server
    assert request(_port(url), "POST", "/api/verdict", body=dict(item=1, verdict="tuck", comment=""))[0] == 403
    assert pd.isna(pd.read_csv(root / "tuck_review.csv").loc[0, "user_verdict"])


def test_review_server_rejects_non_json_or_foreign_origin_posts(server):
    _, url = server
    tok, p, body = _token(url), _port(url), dict(item=1, verdict="tuck", comment="")
    assert request(p, "POST", "/api/verdict", headers={"X-Session-Token": tok, "Content-Type": "text/plain"}, body=body)[0] == 415
    assert request(p, "POST", "/api/verdict", headers={"X-Session-Token": tok, "Origin": "http://evil.example"}, body=body)[0] == 403


def test_review_server_blocks_encoded_traversal(server):
    _, url = server
    for path in ("/%2e%2e/%2e%2e/etc/passwd", "/items/..%2f..%2f..%2fetc%2fpasswd"):
        st, _, b = request(_port(url), "GET", path)
        assert st in (403, 404) and b"root:" not in b
