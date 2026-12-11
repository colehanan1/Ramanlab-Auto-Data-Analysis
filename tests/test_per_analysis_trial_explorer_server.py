import json, re, socket, threading, urllib.parse
import pandas as pd, pytest
from per_analysis import fig_style, local_http as lh, trial_explorer as te
from _explorer_fixtures import K0, K1, K2, K3, fake_layer, live_server  # noqa: F401  (fixture)
from _http_client import request

q = lambda k: urllib.parse.quote(k, safe="")
def _json(b): return json.loads(b, parse_constant=lambda c: pytest.fail(f"non-JSON constant {c}"))
def _get(s, path, **kw): return request(s.port, "GET", path, **kw)
def _token(s): return re.search(r'<meta name="session-token" content="([^"]+)">', _get(s, "/")[2].decode())[1]
GOOD_NOTE = {"key": K0, "flag": "revisit", "note": 'tuck, then "curl"\nline 2'}

def test_notes_store_creates_header_and_round_trips_special_characters(tmp_path):
    p = tmp_path / "S" / "explorer_notes.csv"
    ns = te.NotesStore(p, valid_keys={"k1", "k2"})
    assert p.read_text().splitlines() == ["trial_key,flag,note,updated"]
    ns.save("k1", "revisit", 'tuck, then "curl"\nsecond line')
    again = te.NotesStore(p, valid_keys={"k1", "k2"})
    assert again.get("k1")["note"] == 'tuck, then "curl"\nsecond line' and again.get("k1")["flag"] == "revisit"
    assert again.get("k2") == {"flag": "", "note": "", "updated": ""}

def test_notes_store_validates_and_removes_empty_rows(tmp_path):
    p = tmp_path / "n.csv"; ns = te.NotesStore(p, valid_keys={"k1"})
    for bad in (("nope", "", "x"), ("k1", "maybe", ""), ("k1", "", "x" * (te.MAX_NOTE_CHARS + 1))):
        with pytest.raises(ValueError):
            ns.save(*bad)
    ns.save("k1", "interesting", ""); ns.save("k1", "", "")
    assert pd.read_csv(p).empty

def test_notes_store_writes_atomically_under_concurrency(tmp_path):
    p = tmp_path / "n.csv"; ns = te.NotesStore(p, valid_keys={f"k{i}" for i in range(40)})
    ts = [threading.Thread(target=ns.save, args=(f"k{i}", "revisit", f"n{i}")) for i in range(40)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert sorted(pd.read_csv(p)["trial_key"]) == sorted(f"k{i}" for i in range(40))
    assert not list(tmp_path.glob("*.tmp"))

def test_notes_store_keeps_rows_for_trials_outside_this_session(tmp_path):     # Review Focus 5
    p = tmp_path / "n.csv"
    pd.DataFrame([{"trial_key": "k9", "flag": "revisit", "note": "from a session with other --cohorts",
                   "updated": "2026-12-01T10:00:00"}]).to_csv(p, index=False)
    ns = te.NotesStore(p, {"k1"})
    ns.save("k1", "interesting", "x")
    rows = pd.read_csv(p, dtype=str, keep_default_na=False).set_index("trial_key")
    assert set(rows.index) == {"k1", "k9"}
    assert rows.loc["k9"].tolist() == ["revisit", "from a session with other --cohorts", "2026-12-01T10:00:00"]
    assert ns.all()["k9"]["flag"] == "revisit"                   # read and kept, never edited
    with pytest.raises(ValueError):
        ns.save("k9", "", "")                                    # only save refuses a key this session did not load
    with p.open("a") as fh:                                      # another explorer process adds a row meanwhile
        fh.write("k8,revisit,late,2026-12-02T09:00:00\n")
    ns.save("k1", "", "")
    assert set(pd.read_csv(p)["trial_key"]) == {"k8", "k9"}

def test_index_page_embeds_the_session_token(live_server):
    st, h, _ = _get(live_server, "/")
    assert st == 200 and h["Content-Type"].startswith("text/html") and _token(live_server) == live_server.srv.guard.token

def test_api_config_takes_colors_from_fig_style_and_pins_the_titles(live_server):
    c = _json(_get(live_server, "/api/config")[2])
    assert (c["colors"]["per"], c["colors"]["abd"], c["colors"]["null"], c["colors"]["odor"]) == \
        (fig_style.PER, fig_style.ABD, fig_style.NULL, fig_style.ODOR_SHADE)
    fig_style.check_panel(list(c["colors"].values()))               # no forbidden pair anywhere on the page
    # Motifs get labelled lanes, never colours. One strip puts every motif next to every other, and
    #   node /tmp/claude-1000/bundled-skills/*/*/dataviz/scripts/validate_palette.js \
    #     "#2a78d6,#eb6834,#1baf7a,#eda100,#e87ba4,#008300,#6250d6,#e34948" --mode light --pairs all
    # (config.PALETTE_8; run 2026-12-11) printed "[FAIL] CVD separation worst all-pairs #008300↔#eb6834 ΔE 3.2
    # (protan)" and "[FAIL] Normal-vision floor worst all-pairs #e34948↔#eb6834 ΔE 7.1 (normal)", exit 1.
    # The default adjacent-pairs run passes (CVD 9.1, normal 19.6), which is not the question for one strip.
    # The same --pairs all run on fig_style.CATEGORICAL (plan 0's replacement, "#257de0,#f47230,#00b894,#f2a600,
    # #ee7fac,#008a17,#6a4ce2,#ec4647") fails too: CVD #008a17↔#f47230 ΔE 3.6 (protan), normal #ec4647↔#f47230
    # ΔE 9.4, exit 1. Only CATEGORICAL[:3] passes (ALL_PAIRS_SLOTS = 3), and a motif table can hold more motifs.
    assert "motif_colors" not in c
    assert c["titles"] == {"trial": te.TRIAL_TITLE, "group": te.GROUP_TITLE, "data_rules": te.DATA_RULES}
    assert te.TRIAL_TITLE == "One trial: proboscis (PER) and abdomen around odor onset, with the video"
    assert te.GROUP_TITLE == "Selected trials pooled: mean PER and median abdomen around odor onset"
    assert te.DATA_RULES == "unflagged flies; no light trials; Sensitivity flies in the day window only"
    assert [s["key"] for s in c["signals"]] == list(te.SIGNAL_KEYS) and c["window"] == [-10.0, 35.0]
    assert c["floor"] == {"min_flies": 8, "min_trials": 20} and c["flags"] == list(te.FLAGS)

def test_api_trials_filters_counts_and_rejects_unknown_fields(live_server):
    b = _json(_get(live_server, "/api/trials?cohort=odor10sp&group=trained")[2])
    assert (b["n_trials"], b["n_flies"], len(b["rows"])) == (15, 5, 15)
    assert _json(_get(live_server, "/api/trials?sens_set=pre")[2])["n_trials"] == 33          # D1 filter over HTTP
    assert _get(live_server, "/api/trials?odour=x")[0] == 400 and _get(live_server, "/api/trials?sens_set=naive")[0] == 400

def test_api_facets_lists_every_filter(live_server):
    assert set(_json(_get(live_server, "/api/facets")[2])) == set(te.FILTER_FIELDS)

def test_api_trial_returns_traces_events_video_and_note(live_server):
    b = _json(_get(live_server, "/api/trial?key=" + q(K0))[2])
    assert len(b["signals"]["per_eu"]) == 1800 and b["video"]["available"] is True
    assert b["note"] == {"flag": "", "note": "", "updated": ""}
    assert [m["name"] for m in b["motif_lanes"]] == ["proboscis flick", "abdomen curl"]       # motif 1, then 3
    assert _get(live_server, "/api/trial?key=" + q("../../etc/passwd"))[0] == 404
    assert _get(live_server, "/api/trial")[0] == 400

def test_api_group_returns_pooled_summary(live_server):
    b = _json(_get(live_server, "/api/group?cohort=odor10sp&max_traces=3")[2])
    assert b["n_trials"] == 30 and len(b["keys_shown"]) == 3
    assert _get(live_server, "/api/group?max_traces=0")[0] == 400 and _get(live_server, "/api/group?max_traces=abc")[0] == 400

def test_video_endpoint_serves_206_byte_ranges_of_a_real_mp4(live_server):
    size = live_server.tiny.stat().st_size
    st, h, b = _get(live_server, "/video?key=" + q(K0), headers={"Range": "bytes=0-99"})
    assert st == 206 and h["Content-Type"] == "video/mp4" and h["Content-Range"] == f"bytes 0-99/{size}"
    assert b == live_server.tiny.read_bytes()[:100]
    st, h, b = _get(live_server, "/video?key=" + q(K0))
    assert st == 200 and len(b) == size and h["Accept-Ranges"] == "bytes"
    assert _get(live_server, "/video?key=" + q(K0), headers={"Range": f"bytes={size}-"})[0] == 416

def test_video_endpoint_404s_without_a_video(live_server):
    st, _, b = _get(live_server, "/video?key=" + q(K2))
    assert st == 404 and "no video" in _json(b)["error"]

@pytest.mark.parametrize("path", ["/static/../trial_explorer.py", "/static/%2e%2e/trial_explorer.py", "/../../etc/passwd",
                                  "/%2e%2e/%2e%2e/etc/passwd", "/static/explorer_core.js/../../local_http.py"])
def test_paths_outside_the_served_files_are_refused(live_server, path):
    st, _, b = _get(live_server, path)
    assert st in (403, 404) and b"import" not in b and b"root:" not in b

def test_static_route_serves_the_core_script(live_server):
    st, h, _ = _get(live_server, "/static/explorer_core.js")
    assert st == 200 and h["Content-Type"].startswith("application/javascript")

@pytest.mark.parametrize("headers,status", [
    ({"Host": "evil.example:{port}"}, 403), ({"Host": None}, 403), ({"X-Session-Token": None}, 403),
    ({"X-Session-Token": "wrong"}, 403), ({"Content-Type": "text/plain"}, 415), ({"Content-Type": None}, 415),
    ({"Origin": "http://evil.example"}, 403), ({"Origin": "null"}, 403),
    ({"Content-Length": str(lh.MAX_BODY_BYTES + 1)}, 413)])
def test_every_guard_rejection_on_the_note_endpoint(live_server, headers, status):
    hdr = {"X-Session-Token": _token(live_server),
           **{k: v.format(port=live_server.port) if isinstance(v, str) else v for k, v in headers.items()}}
    assert request(live_server.port, "POST", "/api/note", headers=hdr, body=GOOD_NOTE)[0] == status
    assert live_server.notes.read_text().splitlines() == ["trial_key,flag,note,updated"]       # nothing written

def test_foreign_host_cannot_read_the_api(live_server):
    assert _get(live_server, "/api/trials", headers={"Host": f"evil.example:{live_server.port}"})[0] == 403

def test_note_round_trip(live_server):
    hdr = {"X-Session-Token": _token(live_server), "Origin": f"http://127.0.0.1:{live_server.port}"}
    st, _, b = request(live_server.port, "POST", "/api/note", headers=hdr, body=GOOD_NOTE)
    assert st == 200 and _json(b)["flag"] == "revisit"
    assert _json(_get(live_server, "/api/notes")[2])[K0]["note"] == GOOD_NOTE["note"]
    assert _json(_get(live_server, "/api/trials?flag=revisit")[2])["n_trials"] == 1
    assert pd.read_csv(live_server.notes).loc[0, "trial_key"] == K0
    for bad in ({"key": "nope", "flag": "", "note": "x"}, {"key": K0, "flag": "maybe", "note": ""}, [1, 2]):
        assert request(live_server.port, "POST", "/api/note", headers=hdr, body=bad)[0] == 400

def test_port_in_use_gives_a_clear_message(tmp_path):
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0)); sk.listen()
        with pytest.raises(SystemExit, match="in use"):
            te.make_explorer_server(te.ExplorerData.from_frames(*fake_layer()), port=sk.getsockname()[1],
                                    notes_path=tmp_path / "n.csv")


def test_api_config_carries_the_motif_status(live_server):
    c = _json(_get(live_server, "/api/config")[2])
    assert c["motif_status"] == live_server.srv.explorer.motif_status and c["motif_status"] == "motif overlay on: 2 segments"
    live_server.srv.explorer.motif_status = "motif overlay off: P's files not found (/x/P_runs.parquet)"
    assert _json(_get(live_server, "/api/config")[2])["motif_status"] == "motif overlay off: P's files not found (/x/P_runs.parquet)"
