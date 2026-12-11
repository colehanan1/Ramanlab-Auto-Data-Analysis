import email.message, json, shutil, socket, struct, subprocess, threading
import pytest
from per_analysis import local_http as lh
from _http_client import request

def _h(**kv):
    m = email.message.Message()
    for k, v in kv.items():
        m[k.replace("_", "-")] = v
    return m

GOOD = dict(Host="127.0.0.1:8790", Content_Type="application/json", Content_Length="2", X_Session_Token="T")

def test_allowed_hosts_are_loopback_plus_the_bound_host():
    assert lh.allowed_hosts(8790) == {"127.0.0.1:8790", "localhost:8790"}
    assert lh.allowed_hosts(8790, "100.94.160.60") == {"127.0.0.1:8790", "localhost:8790", "100.94.160.60:8790"}

def test_check_host_accepts_only_allowed_hosts():
    g = lh.Guard(port=8790, token="T")
    assert g.check_host(_h(Host="127.0.0.1:8790")) is None and g.check_host(_h(Host="LocalHost:8790")) is None
    for bad in ("evil.example:8790", "127.0.0.1:8777", "127.0.0.1"):
        assert g.check_host(_h(Host=bad)) == (403, "host not allowed")
    assert g.check_host(_h()) == (403, "host not allowed")

def test_check_post_needs_json_allowed_origin_token_and_a_sane_length():
    g = lh.Guard(port=8790, token="T")
    drop = lambda k: _h(**{a: b for a, b in GOOD.items() if a != k})
    assert g.check_post(_h(**GOOD)) is None
    assert g.check_post(_h(**GOOD, Origin="http://localhost:8790")) is None
    assert g.check_post(_h(**{**GOOD, "Content_Type": "application/json; charset=utf-8"})) is None
    assert g.check_post(drop("Content_Type")).status == 415
    assert g.check_post(_h(**{**GOOD, "Content_Type": "text/plain"})).status == 415
    assert g.check_post(_h(**GOOD, Origin="http://evil.example")).status == 403
    assert g.check_post(_h(**GOOD, Origin="null")).status == 403
    assert g.check_post(drop("X_Session_Token")).status == 403
    assert g.check_post(_h(**{**GOOD, "X_Session_Token": "t"})).status == 403
    assert g.check_post(drop("Content_Length")).status == 411
    assert g.check_post(_h(**{**GOOD, "Content_Length": str(lh.MAX_BODY_BYTES + 1)})).status == 413
    assert g.check_post(_h(**{**GOOD, "Host": "evil.example:8790"})).status == 403

def test_safe_join_refuses_escapes(tmp_path):
    root = tmp_path / "root"; (root / "items").mkdir(parents=True); (root / "items" / "a.mp4").write_bytes(b"x")
    (tmp_path / "secret.txt").write_text("s"); (root / "link").symlink_to(tmp_path / "secret.txt")
    assert lh.safe_join(root, "/items/a.mp4") == (root / "items" / "a.mp4").resolve()
    assert lh.safe_join(root, "//etc/passwd") == (root / "etc" / "passwd").resolve()      # stays inside root
    for bad in ("/../secret.txt", "/%2e%2e/secret.txt", "/items/..%2f..%2fsecret.txt", "/link"):
        assert lh.safe_join(root, bad) is None

def test_inject_token_adds_meta_and_shim_once():
    out = lh.inject_token(b"<!DOCTYPE html><html><HEAD lang=en><title>x</title></HEAD><body></body></html>", "TOK").decode()
    meta = '<meta name="session-token" content="TOK">'
    assert out.count(meta) == 1 and out.index("<HEAD lang=en>") < out.index(meta) < out.index("<title>")
    assert lh.TOKEN_HEADER in out
    assert lh.inject_token(b"<p>no head</p>", "TOK").decode().startswith(meta)

def test_token_shim_adds_the_header_to_posts_only():
    node = shutil.which("node") or pytest.skip("node not installed")
    js = ("const calls=[];globalThis.window={fetch:(u,o)=>{calls.push([u,o]);return Promise.resolve()}};"
          "globalThis.document={querySelector:()=>({content:'TOK'})};" + lh.TOKEN_SHIM_JS +
          ";window.fetch('api/x',{method:'POST',headers:{'Content-Type':'application/json'}});window.fetch('api/y');"
          "console.log(JSON.stringify(calls.map(([u,o])=>[u,new Headers((o||{}).headers||{}).get('x-session-token'),"
          "new Headers((o||{}).headers||{}).get('content-type')])))")
    out = subprocess.run([node, "-e", js], capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == [["api/x", "TOK", "application/json"], ["api/y", None, None]]

@pytest.mark.parametrize("hdr,want", [(None, None), ("items=0-1", None), ("bytes=10-19", (10, 19)), ("bytes=90-", (90, 99)),
                                      ("bytes=-10", (90, 99)), ("bytes=0-1000", (0, 99)), ("bytes=0-1,5-6", (0, 1))])
def test_parse_range(hdr, want):
    assert lh.parse_range(hdr, 100) == want

@pytest.mark.parametrize("hdr", ["bytes=100-", "bytes=5-2", "bytes=abc", "bytes=-0", "bytes=-"])
def test_parse_range_rejects_unsatisfiable(hdr):
    with pytest.raises(ValueError):
        lh.parse_range(hdr, 100)

class _Toy(lh.GuardedHandler):
    def route_get(self, path, query):
        if path == "/file":
            return self.send_file(self.server.file, "application/octet-stream")
        if path == "/page":
            return self.send_html(b"<html><head><title>t</title></head><body>hi</body></html>")
        if path == "/boom":
            raise RuntimeError("secret detail")
        raise lh.HTTPError(404, "not found")

    def route_post(self, path, body):
        self.send_json(200, {"got": body})

class _ToyServer(lh.GuardedServer):
    def __init__(self, address, handler):
        self.errors, self.done = [], threading.Event()
        super().__init__(address, handler)

    def handle_error(self, request, client_address):   # ThreadingMixIn's catch-all for whatever a handler lets escape
        self.errors.append(client_address)

    def shutdown_request(self, request):               # runs once per connection, after the handler and handle_error
        super().shutdown_request(request)
        self.done.set()

@pytest.fixture
def toy(tmp_path):
    f = tmp_path / "f.bin"; f.write_bytes(bytes(range(256)) * 32768)            # 8 MiB
    srv = _ToyServer(("127.0.0.1", 0), _Toy); srv.file = f
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown(); srv.server_close()

def test_send_file_serves_ranges_full_files_and_416(toy):
    p, size = toy.server_address[1], 8 << 20
    s, h, b = request(p, "GET", "/file", headers={"Range": "bytes=10-19"})
    assert s == 206 and b == bytes(range(10, 20)) and h["Content-Range"] == f"bytes 10-19/{size}"
    s, h, b = request(p, "HEAD", "/file")
    assert s == 200 and h["Accept-Ranges"] == "bytes" and int(h["Content-Length"]) == size and b == b""
    s, h, _ = request(p, "GET", "/file", headers={"Range": f"bytes={size}-"})
    assert s == 416 and h["Content-Range"] == f"bytes */{size}"

@pytest.mark.parametrize("method,headers,status", [
    ("GET", {"Host": "evil.example:{p}"}, 403), ("GET", {"Host": None}, 403),
    ("POST", {"X-Session-Token": None}, 403), ("POST", {"X-Session-Token": "wrong"}, 403),
    ("POST", {"Content-Type": "text/plain"}, 415), ("POST", {"Origin": "http://evil.example"}, 403),
    ("POST", {"Content-Length": str(lh.MAX_BODY_BYTES + 1)}, 413)])
def test_guarded_server_refuses_bad_requests(toy, method, headers, status):
    p = toy.server_address[1]
    hdr = {k: v.format(p=p) if isinstance(v, str) else v for k, v in headers.items()}
    if method == "POST":
        hdr = {"X-Session-Token": toy.guard.token, **hdr}
    s, _, b = request(p, method, "/page" if method == "GET" else "/echo", headers=hdr,
                      body={"a": 1} if method == "POST" else None)
    assert s == status and b"hi" not in b and b"got" not in b

def test_guarded_server_accepts_a_good_post_and_rejects_bad_json(toy):
    p, tok = toy.server_address[1], toy.guard.token
    s, _, b = request(p, "POST", "/echo", headers={"X-Session-Token": tok, "Origin": f"http://127.0.0.1:{p}"}, body={"a": 1})
    assert s == 200 and json.loads(b) == {"got": {"a": 1}}
    assert request(p, "POST", "/echo", headers={"X-Session-Token": tok}, body=b"[1, 2]")[0] == 400
    assert request(p, "POST", "/echo", headers={"X-Session-Token": tok}, body=b"{not json")[0] == 400

def test_html_responses_carry_the_token_and_a_self_only_csp(toy):
    s, h, b = request(toy.server_address[1], "GET", "/page")
    assert s == 200 and f'content="{toy.guard.token}"' in b.decode() and "default-src 'self'" in h["Content-Security-Policy"]

def test_route_errors_return_500_without_details(toy):
    s, _, b = request(toy.server_address[1], "GET", "/boom")
    assert s == 500 and json.loads(b) == {"error": "internal error"}

def test_aborted_range_request_does_not_break_the_server(toy, capfd):   # Review Focus 2
    p = toy.server_address[1]
    sk = socket.create_connection(("127.0.0.1", p))
    sk.sendall(f"GET /file HTTP/1.1\r\nHost: 127.0.0.1:{p}\r\nRange: bytes=0-\r\n\r\n".encode())
    sk.recv(1024)
    sk.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)); sk.close()     # reset mid-transfer
    assert toy.done.wait(10)                                   # the aborted request's handler has returned
    # Each request runs in its own thread and socketserver catches whatever escapes, so a later 206 alone
    # proves nothing: the pipe error must be swallowed in the handler, with no traceback.
    assert toy.errors == [] and "Traceback" not in capfd.readouterr().err
    s, _, b = request(p, "GET", "/file", headers={"Range": "bytes=0-3"})
    assert s == 206 and b == bytes([0, 1, 2, 3])
