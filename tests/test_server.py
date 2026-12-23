"""Server tests on a temporary offline database (no MongoDB, no internet needed).

Run:  python -m pytest -q tests
"""
import importlib.util
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="agrisense-test-"))
os.environ.pop("MONGODB_URI", None)
os.environ["AGRISENSE_DB_FILE"] = str(TMP / "db.json")
os.environ["ADMIN_PASSWORD"] = "test-admin-pass"
os.environ["ADMIN_USER"] = "admin"
sys.path.insert(0, str(ROOT))

from agrisense import auth, db, fieldbook, warehouse  # noqa: E402

warehouse.DB_PATH = TMP / "warehouse.db"               # never the real sensor history, and a fresh clone has none
warehouse.init()


def load_server():
    spec = importlib.util.spec_from_file_location("agrisense_server_test", ROOT / "server" / "app.py")
    mod = importlib.util.module_from_spec(spec)
    sys.argv = ["app.py", "--sim", "--no-browser"]
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    srv = load_server()
    with TestClient(srv.app) as c:          # runs the startup: database setup and the default admin
        yield c


def token(client, user="admin", pw="test-admin-pass"):
    r = client.post("/api/auth/login", json={"username": user, "password": pw})
    assert r.status_code == 200, r.text
    return {"Authorization": "Bearer " + r.json()["token"]}


# ------------------------------------------------------------------ database
def test_health_reports_offline_mode_and_count(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    j = r.json()
    assert j["ok"] and j["db"] == "offline" and isinstance(j["records"], int)
    assert j["sign_in_required"] is True                  # an admin exists, so admin routes are locked


def test_offline_file_survives_a_restart(client):
    pid = fieldbook.add_plot(dict(name="Test plot", village="Testpura", lat=13.1, lon=78.1, planted="2026-11-01"))
    assert Path(os.environ["AGRISENSE_DB_FILE"]).exists()
    db.reset()                                            # forget the in-memory copy, read the file again
    p = fieldbook.get_plot(pid)
    assert p and p["name"] == "Test plot" and p["current_stage"]


def test_ids_stay_whole_numbers_and_increase(client):
    a = fieldbook.add_plot(dict(name="A"))
    b = fieldbook.add_plot(dict(name="B"))
    assert isinstance(a, int) and b == a + 1


def test_report_review_and_followup_flow(client):
    pid = fieldbook.add_plot(dict(name="Flow plot", village="Flowpura", lat=13.2, lon=78.2))
    rid = fieldbook.add_report(dict(plot_id=pid, thumb=b"\xff\xd8jpeg", observations=["rings"],
                                    result=dict(label="Early blight", probability=0.8, confidence="medium", alert="orange", needs_expert=True)))
    rep = fieldbook.get_report(rid)
    assert rep["status"] == "pending" and rep["has_photo"] and rep["plot_name"] == "Flow plot"
    assert fieldbook.report_thumb(rid) == b"\xff\xd8jpeg"
    assert any(r["id"] == rid for r in fieldbook.list_reports(status="pending"))
    done = fieldbook.review(rid, "confirm", None, "seen on site", "tester")
    assert done["status"] == "confirmed" and done["final_label"] == "Early blight"
    m = fieldbook.map_view()
    assert any(x["id"] == pid and x["last"]["id"] == rid for x in m["plots"])


def test_concurrent_setup_runs_once(client):
    """Eight servers starting together: the steps run exactly once, the rest wait or take the fast path."""
    db.get()["meta"].delete_one({"_id": "setup"})
    runs, results = [], []

    def steps(d):
        runs.append(1)
        time.sleep(0.3)

    th = [threading.Thread(target=lambda: results.append(db.setup(steps))) for _ in range(8)]
    [t.start() for t in th]
    [t.join() for t in th]
    assert len(runs) == 1
    assert results.count("done") == 1 and set(results) <= {"done", "waited", "ready"}
    assert db.setup(steps) == "ready" and len(runs) == 1      # fast path afterwards


def test_stale_lock_is_taken_over(client):
    db.get()["meta"].delete_one({"_id": "setup"})
    db.get()["meta"].insert_one({"_id": "setup_lock", "owner": "crashed", "until": time.time() - 1})
    assert db.setup(lambda d: None) == "done"


# ------------------------------------------------------------------ passwords and tokens
def test_password_hash_is_salted_and_checked():
    a, b = auth.hash_password("secret-pass"), auth.hash_password("secret-pass")
    assert a != b and a.startswith("pbkdf2_sha256$")
    assert auth.check_password("secret-pass", a) and not auth.check_password("wrong", a)


def test_tokens_expire_and_cannot_be_forged(client):
    t = auth.make_token("admin", "admin", hours=1)
    assert auth.read_token(t)["role"] == "admin"
    assert auth.read_token(t, now=time.time() + 2 * 3600) is None          # expired
    body, sig = t.split(".")
    forged = auth._b64(b'{"u": "admin", "r": "admin", "exp": 9999999999}') + "." + sig
    assert auth.read_token(forged) is None


# ------------------------------------------------------------------ routes
def test_admin_route_needs_sign_in(client):
    r = client.post("/api/alerts/test", json={})
    assert r.status_code == 401
    r = client.post("/api/alerts/test", json={}, headers={"Authorization": "Bearer nonsense"})
    assert r.status_code == 401


def test_expert_can_review_but_not_change_admin_settings(client):
    adm = token(client)
    r = client.post("/api/auth/users", json={"username": "expert1", "password": "expert-pass-1", "role": "expert"}, headers=adm)
    assert r.status_code == 200
    ex = token(client, "expert1", "expert-pass-1")
    assert client.post("/api/health/demo", json={"clear": True}, headers=ex).status_code == 403
    rid = fieldbook.add_report(dict(result=dict(label="Late blight", needs_expert=True)))
    r = client.post(f"/api/health/reports/{rid}/review", json={"verdict": "reject"}, headers=ex)
    assert r.status_code == 200 and r.json()["status"] == "rejected"
    assert client.post("/api/health/demo", json={"clear": True}, headers=adm).status_code == 200


def test_open_routes_stay_open(client):
    assert client.get("/api/plots").status_code == 200
    assert client.post("/api/settings", json={"crop": "rice"}).status_code == 200


def test_wrong_passwords_are_limited(client):
    for _ in range(auth.MAX_PER_USER):
        assert client.post("/api/auth/login", json={"username": "victim", "password": "nope"}).status_code == 401
    r = client.post("/api/auth/login", json={"username": "victim", "password": "nope"})
    assert r.status_code == 429 and "Retry-After" in r.headers


def test_cache_headers(client):
    assert "max-age=604800" in client.get("/static/photos/field-sky.webp").headers["cache-control"]
    assert "max-age=3600" in client.get("/static/manifest.webmanifest").headers["cache-control"]
    page = client.get("/")
    assert "no-cache" in page.headers["cache-control"]                       # always checked for a newer version...
    again = client.get("/", headers={"If-None-Match": page.headers["etag"]})
    assert again.status_code == 304 and not again.content                    # ...and not sent again when it is the same


def test_boot_matches_the_separate_answers(client):
    b = client.get("/api/boot").json()
    for key, url in {"meta": "/api/health/meta", "plots": "/api/plots", "map": "/api/health/map",
                     "followups": "/api/health/followups", "warnings": "/api/health/warnings"}.items():
        assert b[key] == client.get(url).json(), key
    assert set(client.get("/api/boot/weather").json()) == {"plan", "outlook"}


def test_bot_routes_need_a_key_online(client, monkeypatch):
    """Offline the Telegram workflow needs nothing; online these routes need the BOT_KEY secret."""
    assert client.get("/api/bot/outbox").status_code == 200
    monkeypatch.setattr(db, "mode", lambda: "mongodb")
    monkeypatch.delenv("BOT_KEY", raising=False)
    assert client.get("/api/bot/outbox").status_code == 403
    monkeypatch.setenv("BOT_KEY", "k" * 24)
    assert client.get("/api/bot/outbox", headers={"X-Bot-Key": "wrong"}).status_code == 403
    assert client.get("/api/bot/outbox", headers={"X-Bot-Key": "k" * 24}).status_code == 200


def test_changing_admin_password_on_the_server_resets_it(client, monkeypatch):
    def stored(pw):
        return auth.check_password(pw, db.get()["users"].find_one({"username": "admin"})["password"])
    monkeypatch.setenv("ADMIN_PASSWORD", "a-brand-new-one")
    auth.ensure_admin_from_env()
    assert stored("a-brand-new-one") and not stored("test-admin-pass")
    monkeypatch.setenv("ADMIN_PASSWORD", "test-admin-pass")
    auth.ensure_admin_from_env()
    before = db.get()["users"].find_one({"username": "admin"})["password"]
    auth.ensure_admin_from_env()                       # same value again: nothing changes
    assert stored("test-admin-pass") and db.get()["users"].find_one({"username": "admin"})["password"] == before


def test_wrong_address_gets_a_page_and_api_calls_get_json(client):
    page = client.get("/no-such-page", headers={"Accept": "text/html"})
    assert page.status_code == 404 and "This page doesn" in page.text and 'href="/#health"' in page.text
    api = client.get("/api/health/reports/999999/advisory")
    assert api.status_code == 404 and api.json()["detail"]
    assert client.get("/favicon.ico").status_code == 200


# ------------------------------------------------------------------ farmer accounts
def join(client, name):
    r = client.post("/api/auth/signup", json={"username": name, "password": "long-enough-pw", "name": name.title(), "village": "Testpura"})
    assert r.status_code == 200, r.text
    client.cookies.clear()                                # tests send the header; the cookie has its own test
    return {"Authorization": "Bearer " + r.json()["token"]}


def test_signup_rules(client):
    ok = {"username": "ravi.k", "password": "long-enough-pw", "name": "Ravi"}
    assert client.post("/api/auth/signup", json={**ok, "password": "short"}).status_code == 400
    assert client.post("/api/auth/signup", json={**ok, "username": "a b"}).status_code == 400
    assert client.post("/api/auth/signup", json={**ok, "name": " "}).status_code == 400
    assert client.post("/api/auth/signup", json={**ok, "username": "Admin"}).status_code == 409
    r = client.post("/api/auth/signup", json={**ok, "role": "admin"})
    assert r.status_code == 200 and r.json()["role"] == "farmer"      # nobody can make themselves staff
    assert client.post("/api/auth/signup", json=ok).status_code == 409
    client.cookies.clear()


def test_farmer_sees_only_their_own_plots_and_checks(client):
    a, b, staff = join(client, "asha"), join(client, "babu"), token(client)
    client.cookies.clear()
    body = {"name": "Asha north", "village": "Hidden", "lat": 13.5, "lon": 78.5, "sensor": 1, "synthetic": 1, "user": "babu"}
    p = client.post("/api/plots", json=body, headers=a).json()
    assert p["user"] == "asha" and p["owner"] == "Asha" and not p["sensor"] and not p["synthetic"]
    seen = {"observations": "white_growth,water_soaked"}              # the leaf model isn't loaded in tests, so no photo here...
    rid = client.post("/api/health/assess", data={"plot_id": p["id"], **seen}, headers=a).json()["report_id"]
    quick = client.post("/api/health/assess", data=seen, headers=a).json()["report_id"]      # without a plot: private too
    db.get()["reports"].update_many({"id": {"$in": [rid, quick]}}, {"$set": {"thumb": b"jpeg", "has_photo": True}})   # ...but stored ones must be safe
    client.post(f"/api/health/reports/{rid}/review", json={"verdict": "confirm", "note": "SECRETNOTE"}, headers=staff)
    lists = ["/api/plots", "/api/health/map", "/api/health/reports?n=500", "/api/health/followups", "/api/health/timeline",
             "/api/health/warnings", "/api/boot", "/api/health/labels.csv?synthetic=true"]
    for who, sees in ((a, True), (staff, True), (b, False), ({}, False)):
        text = "".join(client.get(u, headers=who).text for u in lists)
        assert ("Asha north" in text) is sees and ("SECRETNOTE" in text) is sees, who
        for i in (rid, quick):
            for u in ("", "/photo", "/advisory"):
                assert client.get(f"/api/health/reports/{i}{u}", headers=who).status_code == (200 if sees else 404), (i, u, who)
        assert client.get(f"/api/health/reports?plot_id={p['id']}", headers=who).json() == [] or sees
    mine = client.get("/api/health/map", headers=a).json()["plots"]
    assert [x["name"] for x in mine] == ["Asha north"]                # and none of the public ones
    for who in (b, {}):                                               # nor can others write to it or read it through a check
        assert client.post("/api/health/assess", data={"plot_id": p["id"]}, headers=who).status_code == 404
        assert client.post("/api/health/assess", data={"parent_id": rid}, headers=who).status_code == 404
    assert client.post(f"/api/plots/{p['id']}", json={"name": "x"}, headers=b).status_code == 404
    assert client.post(f"/api/plots/{p['id']}", json={"name": "Asha north 2"}, headers=a).json()["name"] == "Asha north 2"


def test_farmers_cannot_do_staff_work(client):
    h = join(client, "chitra")
    assert client.post("/api/plots", json={"name": "no account"}).status_code == 401
    assert client.post("/api/health/reports/1/review", json={"verdict": "confirm"}, headers=h).status_code == 403
    assert client.post("/api/health/demo", json={"clear": True}, headers=h).status_code == 403
    assert client.get("/api/farmers", headers=h).status_code == 403
    assert client.get("/api/farmers").status_code == 401
    assert "chitra" in [f["username"] for f in client.get("/api/farmers", headers=token(client)).json()]
    client.cookies.clear()


def test_session_cookie_reads_but_never_writes(client):
    r = client.post("/api/auth/signup", json={"username": "devi", "password": "long-enough-pw", "name": "Devi"})
    c = r.headers["set-cookie"].lower()
    assert "httponly" in c and "samesite=lax" in c
    assert client.get("/api/auth/me").json()["user"]["username"] == "devi"
    assert client.post("/api/plots", json={"name": "by cookie"}).status_code == 401
    client.post("/api/auth/logout")
    assert client.get("/api/auth/me").json()["user"] is None


def test_signups_from_one_address_are_limited(client):
    h = {"X-Forwarded-For": "203.0.113.9"}
    codes = [client.post("/api/auth/signup", json={"username": f"many{i}", "password": "long-enough-pw", "name": "M"}, headers=h).status_code
             for i in range(auth.MAX_SIGNUPS + 1)]
    client.cookies.clear()
    assert codes[:-1] == [200] * auth.MAX_SIGNUPS and codes[-1] == 429


def test_weather_follows_the_persons_own_position(client):
    p = client.get("/api/health/plan?lat=16.3471&lon=75.6182").json()
    assert (p["lat"], p["lon"]) == (16.35, 75.62)                       # used, and only to about 1 km
    assert client.get("/api/health/outlook?lat=16.3471&lon=75.6182").json()["lat"] == 16.35
    assert client.get("/api/health/plan?lat=999&lon=0").json()["lat"] != 999
    before = client.get("/api/bot/status").json()["location"]
    client.post("/api/settings", json={"lat": 1, "lon": 2})             # a visitor cannot move the shared field...
    assert client.get("/api/bot/status").json()["location"] == before
    client.post("/api/settings", json=before, headers=token(client))    # ...but staff can set it
    client.cookies.clear()


def _forecast(hours=168, temp=22.0):
    from datetime import datetime, timedelta, timezone
    t0 = datetime.now(timezone.utc).replace(tzinfo=None).replace(minute=0, second=0, microsecond=0) - timedelta(hours=72)
    return dict(utc_offset_seconds=0, hourly=dict(
        time=[(t0 + timedelta(hours=i)).strftime("%Y-%m-%dT%H:%M") for i in range(hours)],
        temperature_2m=[temp] * hours, relative_humidity_2m=[95] * hours,
        precipitation=[0.2] * hours, wind_speed_10m=[5.0] * hours))


def test_browser_forecast_helps_only_its_sender(client, monkeypatch):
    import urllib.request

    def refused(*a, **k):
        raise OSError("HTTP Error 429")
    monkeypatch.setattr(urllib.request, "urlopen", refused)
    q = "?lat=11.11&lon=76.76"
    assert client.get("/api/health/plan" + q).json()["days"] == []
    r = client.post("/api/health/weather", json=dict(lat=11.11, lon=76.76, data=_forecast()))
    assert r.status_code == 200, r.text
    j = r.json()
    assert len(j["plan"]["days"]) == 3 and j["outlook"]["forecast"] and j["outlook"]["risks"]
    check = dict(lat=11.11, lon=76.76, save="false", observations="white_growth")
    assert "Open-Meteo" in client.post("/api/health/assess", data=dict(check, wx=j["id"])).json()["weather_source"]
    # nobody else gets it, and it does not count for another place
    assert "Open-Meteo" not in client.post("/api/health/assess", data=check).json()["weather_source"]
    assert "Open-Meteo" not in client.post("/api/health/assess", data=dict(check, lat=14.0, wx=j["id"])).json()["weather_source"]
    assert client.get("/api/health/plan" + q).json()["days"] == []


def test_bad_browser_forecasts_are_refused(client):
    old = _forecast()
    old["hourly"]["time"] = [t.replace(t[:4], "2020") for t in old["hourly"]["time"]]
    short = _forecast()
    short["hourly"]["precipitation"] = [0]
    for data in ({}, {"hourly": []}, _forecast(temp=900), _forecast(hours=5), old, short):
        assert client.post("/api/health/weather", json=dict(lat=11, lon=76, data=data)).status_code == 400
