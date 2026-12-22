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

from agrisense import auth, db, fieldbook  # noqa: E402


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
