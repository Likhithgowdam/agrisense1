from __future__ import annotations

import argparse
import asyncio
import csv
import gzip
import hashlib
import hmac
import io
import json
import math
import os
import random
import secrets
import sys
import threading
import time
import warnings
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import uvicorn
from fastapi import Body, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agrisense import ANALYTICS, DATA_RAW, LAKE, MODELS, PROCESSED, SAMPLES, rules, warehouse  # noqa: E402
from agrisense.alerts import Notifier  # noqa: E402
from agrisense import auth, bigdata, db, gsheets  # noqa: E402
from agrisense.anomaly import AnomalyDetector  # noqa: E402
from agrisense.knowledge import BIG_DATA_SOURCES, CROP_NAMES, LEAF_INFO  # noqa: E402
from agrisense.leaf_features import extract  # noqa: E402
from agrisense.models import CROP_FEATURES, YIELD_FEATURES, load_or_train  # noqa: E402

try:
    import serial
    from serial.tools import list_ports
except ImportError:  # simulator still works without pyserial
    serial = None

STATIC = Path(__file__).resolve().parent / "static"
CAL_FILE = ROOT / "data" / "calibration.json"
FIELD_FILE = ROOT / "data" / "field.json"           # field location (set on the dashboard's weather card)
STREAM = LAKE / "sensor_stream"
INTERVAL = 2.0
ARDUINO_HINTS = ("arduino", "ch340", "ch341", "usb-serial", "usb serial", "wch", "ftdi", "cp210", "ttyusb", "ttyacm")


# =================================================================== hub
class Hub:
    def __init__(self):
        self.history: deque[dict] = deque(maxlen=1800)
        self.latest: dict | None = None
        self.source = "starting"
        self.port = None
        self.boot = None
        self.clients: set[asyncio.Queue] = set()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.crop = "rice"
        self.rain_24h = None
        self.loc = {"lat": 12.97, "lon": 77.59}
        try:
            self.loc.update(json.loads(FIELD_FILE.read_text()))
        except Exception:
            pass
        self.stored = 0
        self.cal = {"dry": 1015, "wet": 350}
        if CAL_FILE.exists():
            self.cal.update(json.loads(CAL_FILE.read_text()))
        self._buf: list[dict] = []
        self.lock = threading.Lock()
        self.detector = AnomalyDetector()
        self._fitting = False
        self.notifier: Notifier | None = None
        self.missing_streak = 0

    # ---------------------------------------------------------------- ingest
    def ingest(self, raw: dict, source: str):
        now = datetime.now()
        # accept both firmware formats: short keys (air_t, hum, soil_t, soil_raw)
        # and long keys (air_temp, humidity, soil_temp, soil_moisture)
        raw = dict(raw)
        for short, long in (("air_t", "air_temp"), ("hum", "humidity"), ("soil_t", "soil_temp")):
            if raw.get(short) is None and raw.get(long) is not None:
                raw[short] = raw[long]
        self._seq = getattr(self, "_seq", 0) + 1
        raw.setdefault("node", "field-01")
        raw.setdefault("seq", self._seq)
        r = {k: raw.get(k) for k in ("node", "seq", "air_t", "hum", "soil_t", "soil_raw")}
        r["ts"] = now.strftime("%Y-%m-%d %H:%M:%S")
        r["t"] = time.time()
        r["source"] = source
        with self.lock:
            hist = list(self.history)
        sr = r.get("soil_raw")
        board_pct = raw.get("soil_moisture") if sr is None else None
        check = dict(r, soil_raw=0) if board_pct is not None else r  # no raw value to range-check
        r["flags"] = rules.quality_flags(check, hist)
        if sr is not None:
            r["soil_pct"] = rules.soil_pct(sr, self.cal["dry"], self.cal["wet"])
        elif board_pct is not None:  # firmware already converted moisture to %
            r["soil_pct"] = round(min(100.0, max(0.0, float(board_pct))), 1)
        else:
            r["soil_pct"] = None
        r["soil_band"] = rules.soil_band(r["soil_pct"]) if r["soil_pct"] is not None else None
        t, h = r.get("air_t"), r.get("hum")
        r["dew_point"] = rules.dew_point(t, h) if t is not None and h is not None else None
        r["vpd"] = rules.vpd_kpa(t, h) if t is not None and h is not None else None
        recent = [x["hum"] for x in hist[-30:] if x.get("hum") is not None] + ([h] if h is not None else [])
        humid_frac = sum(1 for v in recent if v >= 90) / len(recent) if recent else None
        r["disease_risk"] = rules.disease_risk(t, h, r["soil_pct"], r.get("soil_t"), humid_frac, self.crop)
        r["irrigation"] = rules.irrigation_advice(r["soil_pct"], t, h, self.crop, self.rain_24h)
        r["soil_temp_note"] = rules.soil_temp_advice(r.get("soil_t"))
        # ML anomaly detection (robust covariance model trained on the warehouse history)
        is_anom, score, reason = self.detector.score(r, hist[-1] if hist else None)
        r["anomaly"], r["anomaly_score"], r["anomaly_reason"] = is_anom, score, reason
        if is_anom:
            r["flags"].append(f"anomaly: {reason}")
        self._check_alerts(r)
        with self.lock:
            self.history.append(r)
            self.latest = r
            self._buf.append(r)
            if len(self._buf) >= 1:        # write every reading straight away, so nothing is lost if the app is stopped
                self._flush()
        self.broadcast({"type": "reading", "data": r, "status": self.status()})
        if self.detector.needs_refit() and not self._fitting:
            self._fitting = True
            threading.Thread(target=self.refit, daemon=True).start()

    def refit(self):
        try:
            with self.lock:
                if self._buf:
                    self._flush()
            if self.detector.fit(warehouse.recent(3000)):
                print(f"[anomaly] model retrained on {self.detector.trained_on} readings")
        finally:
            self._fitting = False

    def _check_alerts(self, r):
        n = self.notifier
        if n is None:
            return
        sim = r["source"] == "simulator"
        if sim:
            return                       # sample readings (no sensor plugged in) never raise real alerts
        missing = [k for k in ("air_t", "hum", "soil_t") if r.get(k) is None]
        self.missing_streak = self.missing_streak + 1 if missing else 0
        if self.missing_streak == 3:
            n.raise_alert("device", "critical", "Sensor not responding",
                          f"No data from {', '.join(missing)} for 3 readings in a row. Check the wiring.", sim)
        irr = r.get("irrigation") or {}
        if irr.get("level") == "alert":
            n.raise_alert("irrigation", "warning", irr["action"], irr["reason"], sim)
        for d in r.get("disease_risk") or []:
            if d["level"] == "High":
                n.raise_alert("disease", "critical", f"High {d['name'].lower()} risk",
                              f"Score {d['score']}/100 at {r['air_t']} °C and {r['hum']}% humidity. "
                              f"{d['crops']}: {d['why']}", sim)
        if r.get("anomaly"):
            n.raise_alert("anomaly", "warning", "Unusual sensor reading", r["anomaly_reason"], sim)

    def telegram_status(self) -> str:
        r = self.latest
        if not r:
            return "No readings yet."
        fmt = lambda v, u: "no data" if v is None else f"{v}{u}"
        risks = [d for d in r.get("disease_risk") or [] if d["level"] != "Low"]
        lines = [f"🌱 *AgriSense field status* ({'Arduino' if r['source'] == 'arduino' else 'no sensor connected, sample data'})",
                 f"🌡 Air: {fmt(r['air_t'], ' °C')}   💧 Humidity: {fmt(r['hum'], '%')}",
                 f"🟫 Soil moisture: {fmt(r['soil_pct'], '%')}   Soil temp: {fmt(r['soil_t'], ' °C')}",
                 f"🚿 {(r.get('irrigation') or {}).get('action', '-')}",
                 "🦠 " + (", ".join(f"{d['name']} ({d['level']})" for d in risks) if risks else "Disease risk low"),
                 f"_{r['ts']}_"]
        return "\n".join(lines)

    def _flush(self):
        rows, self._buf = self._buf, []
        try:
            warehouse.insert_readings(rows)
        except Exception as e:
            print("[warehouse] write failed:", e)
        by_date = {}
        for r in rows:
            by_date.setdefault(r["ts"][:10], []).append(r)
        for date, rs in by_date.items():
            d = STREAM / f"date={date}"
            d.mkdir(parents=True, exist_ok=True)
            f = d / "readings.csv"
            new = not f.exists()
            with f.open("a", newline="") as fh:
                w = csv.writer(fh)
                if new:
                    w.writerow(["ts", "node", "seq", "source", "air_t", "hum", "soil_t", "soil_raw",
                                "soil_pct", "dew_point", "vpd", "flags"])
                for r in rs:
                    w.writerow([r["ts"], r["node"], r["seq"], r["source"], r["air_t"], r["hum"], r["soil_t"],
                                r["soil_raw"], r["soil_pct"], r["dew_point"], r["vpd"], "; ".join(r["flags"])])
        self.stored += len(rows)

    def broadcast(self, msg: dict):
        if not self.loop:
            return
        txt = json.dumps(msg, default=float)
        for q in list(self.clients):
            self.loop.call_soon_threadsafe(_offer, q, txt)

    def status(self):
        return dict(source=self.source, port=self.port, boot=self.boot, crop=self.crop,
                    rain_24h=self.rain_24h, calibration=self.cal, stored=self.stored + stream_rows_before,
                    readings=len(self.history), anomaly=self.detector.status,
                    alerts=self.notifier.channel_status() if self.notifier else None)


def _offer(q: asyncio.Queue, txt: str):
    if q.full():
        q.get_nowait()
    q.put_nowait(txt)


hub = Hub()
stream_rows_before = 0


# =================================================================== simulator
class Simulator:
    """Plausible field data so the demo runs even without hardware.
    Dashboard buttons trigger events (watering, humid night, heat wave, sensor fault)."""

    def __init__(self):
        self.seq = 0
        self.air_t, self.hum, self.soil_t, self.soil_raw = 27.0, 62.0, 25.5, 640.0
        self.event, self.event_until = None, 0

    def trigger(self, ev: str):
        if ev == "water":
            self.soil_raw = 380 + random.uniform(-15, 15)
            self.soil_t -= 1.5
        elif ev == "dry":
            self.soil_raw = 920
        self.event, self.event_until = ev, time.time() + 60

    def tick(self) -> dict:
        self.seq += 1
        ev = self.event if time.time() < self.event_until else None
        phase = (time.time() % 600) / 600 * 2 * math.pi        # one "day" every 10 minutes
        t_target, h_target = 28 + 4 * math.sin(phase), 60 - 14 * math.sin(phase)
        if ev == "humid":
            t_target, h_target = 19.5, 95
        elif ev == "heat":
            t_target, h_target = 37, 32
        self.air_t += (t_target - self.air_t) * 0.15 + random.gauss(0, 0.15)
        self.hum += (h_target - self.hum) * 0.15 + random.gauss(0, 0.6)
        self.soil_t += ((self.air_t - 2.5) - self.soil_t) * 0.03 + random.gauss(0, 0.05)
        self.soil_raw += 1.2 + (0.8 if self.air_t > 32 else 0) + random.gauss(0, 2)   # soil slowly dries
        self.soil_raw = min(1015, max(300, self.soil_raw))
        r = dict(node="sim-01", seq=self.seq, air_t=round(min(50, self.air_t)), hum=round(min(95, max(20, self.hum))),
                 soil_t=round(self.soil_t * 16) / 16, soil_raw=int(self.soil_raw))
        if ev == "fault" and random.random() < 0.6:
            r["air_t"], r["hum"] = None, None           # DHT11 timeout
            if random.random() < 0.5:
                r["soil_t"] = 85.0                      # loose DS18B20 wire -> garbage
        return r


sim = Simulator()


def find_port():
    if serial is None:
        return None
    for p in list_ports.comports():
        text = f"{p.device} {p.description} {p.manufacturer or ''}".lower()
        if any(h in text for h in ARDUINO_HINTS):
            return p.device
    return None


def acquisition_loop(args):
    """Read the Arduino if present; otherwise run the simulator. Hot-plug aware."""
    next_scan = 0
    while True:
        port = None
        if not args.sim and time.time() >= next_scan:
            port = args.port or find_port()
            next_scan = time.time() + 5
        if port and serial is not None:
            try:
                with serial.Serial(port, args.baud, timeout=5) as ser:
                    hub.port, hub.source = port, "arduino"
                    print(f"[serial] connected to {port} @ {args.baud}")
                    hub.broadcast({"type": "status", "status": hub.status()})
                    while True:
                        line = ser.readline().decode("utf-8", "ignore").strip()
                        if not line:
                            continue
                        try:
                            msg = json.loads(line)
                        except json.JSONDecodeError:
                            print("[serial] skip:", line[:80])
                            continue
                        if msg.get("event") == "boot":
                            hub.boot = msg
                            print("[serial] node booted:", msg)
                            continue
                        try:
                            hub.ingest(msg, "arduino")
                        except Exception as e:  # a bad reading must not drop the serial link
                            print("[ingest] error:", e)
            except Exception as e:  # unplugged, permission denied, port busy ...
                print(f"[serial] {port}: {e}")
                if hub.port and hub.notifier:
                    hub.notifier.raise_alert("device", "critical", "Field node offline",
                                             f"Arduino on {hub.port} disconnected: {e}")
                hub.port = None
                if args.port and not args.fallback:
                    hub.source = "disconnected"
                    hub.broadcast({"type": "status", "status": hub.status()})
                    time.sleep(3)
                    continue
        hub.source = "simulator"
        hub.ingest(sim.tick(), "simulator")
        time.sleep(INTERVAL)


# =================================================================== models
M = {}
SK_LOCK = threading.Lock()


def sk(fn, *args):
    """Run one scikit-learn model call at a time.

    scikit-learn wraps its internal steps in warnings.catch_warnings(), which is not
    thread-safe. When several requests (or a random forest's worker threads) do that at
    once, Python's warning filters can be left empty, and the console then fills with
    "sklearn.utils.parallel.delayed should be used with ..." warnings. Serialising the
    calls, and putting the filter back each time, prevents it.
    """
    with SK_LOCK:
        warnings.filterwarnings("ignore", category=UserWarning)
        return fn(*args)



def load_models():
    for name in ("crop_model", "yield_model", "leaf_model"):
        t0 = time.time()
        try:
            M[name], M[name + "_metrics"] = load_or_train(name)
            print(f"[models] {name} ready ({time.time() - t0:.1f}s)")
        except Exception as e:
            print(f"[models] {name} unavailable: {e}")
    # leaf disease: the YOLO network replaces the SVM when its ONNX file and onnxruntime are available
    try:
        from agrisense import leaf_yolo
        y = leaf_yolo.load()
        M["leaf_svm"], M["leaf_svm_metrics"] = M.get("leaf_model"), M.get("leaf_model_metrics")
        M["leaf_model"], M["leaf_model_metrics"] = y, y.metrics
        acc = y.metrics.get("holdout_accuracy")
        print(f"[models] leaf_model: {y.metrics.get('chosen')}" + (f" ({acc * 100:.1f}% on held-out lab photos)" if acc else ""))
    except ImportError:
        print("[models] leaf_model: YOLO needs onnxruntime (pip install onnxruntime); using the SVM for now")
    except Exception as e:
        print(f"[models] leaf_model: YOLO not loaded ({e}); using the SVM")
    if hasattr(M.get("crop_model"), "n_jobs"):
        M["crop_model"].n_jobs = 1          # one row at a time: worker threads only add overhead (and the warning race)
    M["yield_meta"] = json.loads((MODELS / "yield_meta.json").read_text())
    import joblib
    M["yield_hist"] = joblib.load(MODELS / "yield_history.joblib")
    crop_df = pd.read_csv(DATA_RAW / "crop_recommendation.csv")
    M["crop_profile"] = crop_df.groupby("label")[CROP_FEATURES].mean().round(1)
    lf = PROCESSED / "leaf_features.csv"
    if lf.exists():   # average symptom-pixel shares per condition, to explain each diagnosis
        ldf = pd.read_csv(lf, usecols=["label"] + [f"f{i}" for i in range(57, 62)])
        M["leaf_profile"] = {lab: [round(float(v) * 100, 1) for v in g.mean().values] for lab, g in ldf.groupby("label")[[f"f{i}" for i in range(57, 62)]]}
    M["crop_lo"] = crop_df.groupby("label")[CROP_FEATURES].quantile(.1).round(1)    # typical range = middle 80%
    M["crop_hi"] = crop_df.groupby("label")[CROP_FEATURES].quantile(.9).round(1)
    nf = MODELS / "weather_normals.json"
    M["weather_normals"] = json.loads(nf.read_text()) if nf.exists() else {}


# =================================================================== app
SERVE: dict = {}          # host/port the server was started with (for the phone-scanning hint)


def database_setup():
    """Indexes, the old SQLite field book and the default admin, once per database (see db.setup)."""
    from agrisense import fieldbook

    def steps(d):
        fieldbook.ensure_indexes(d)
        n = fieldbook.import_sqlite(d)
        if n:
            print(f"[db] copied {n} rows from the old SQLite field book")
        auth.setup_steps(d)
    how = db.setup(steps)
    auth.ensure_admin_from_env()
    where = "MongoDB Atlas" if db.mode() == "mongodb" else f"offline file {db.offline_file().name}"
    print(f"[db] {where}: {db.count():,} records ({'set up now' if how == 'done' else 'already set up'})")
    if db.mode() == "mongodb" and not auth.has_admin():
        print("[auth] no admin yet: set the ADMIN_PASSWORD secret, or admin pages stay locked")


# ------------------------------------------------------------------ sign-in checks
def _who(request: Request) -> dict | None:
    h = request.headers.get("authorization", "")
    u = auth.read_token(h[7:].strip()) if h.lower().startswith("bearer ") else None
    if not u and request.method == "GET" and request.cookies.get(COOKIE):    # photos, downloads and the first load can't send the header
        u = auth.read_token(request.cookies[COOKIE])
    return u


COOKIE = "agri_session"


def _signed_in(request: Request, r: dict) -> JSONResponse:
    """The sign-in answer, plus the same token in a cookie scripts can't read. It only counts for GET requests."""
    resp = JSONResponse(r)
    _set_cookie(request, resp, r["token"], r["expires_in"])
    return resp


def _set_cookie(request: Request, resp: Response, token: str, seconds: int):
    https = "https" in (request.headers.get("x-forwarded-proto") or request.url.scheme)
    resp.set_cookie(COOKIE, token, max_age=seconds, httponly=True, samesite="lax", secure=https, path="/")


def _addr(request: Request) -> str:
    return (request.headers.get("x-forwarded-for") or (request.client.host if request.client else "")).split(",")[0].strip()


def scope_of(request: Request) -> dict:
    """Which plots and checks this visitor may see (see fieldbook). A farmer: their own. Visitors: the public ones."""
    u = _who(request)
    if u:
        return {} if u["role"] in auth.STAFF else {"user": u["username"]}
    return dict(fieldbook.PUBLIC) if _locked() else {}


def member_required(request: Request):
    """Anyone with an account."""
    return _need(request, auth.ROLES)


def _locked() -> bool:
    """Online, sign-in is always needed. Offline (the laptop), only once an admin exists."""
    return db.mode() == "mongodb" or auth.has_admin()


def _need(request: Request, roles: tuple[str, ...]):
    if not _locked():
        return None
    if not auth.has_admin():
        raise HTTPException(503, "Set the ADMIN_PASSWORD secret on the server and restart it, then sign in.")
    u = _who(request)
    if not u:
        raise HTTPException(401, "Please sign in.")
    if u["role"] not in roles:
        raise HTTPException(403, "Only an admin can do this." if roles == ("admin",) else "Only an expert or admin can do this.")
    return u


def admin_required(request: Request):
    return _need(request, ("admin",))


def staff_required(request: Request):
    """Expert review: an expert or an admin."""
    return _need(request, ("admin", "expert"))


def bot_only(request: Request):
    """The Telegram workflow (n8n). On the laptop it is open; online it needs the BOT_KEY secret in an
    X-Bot-Key header, because these routes hold farmers' chat ids and messages."""
    if db.mode() != "mongodb":
        return
    key = os.environ.get("BOT_KEY", "")
    if not key or not hmac.compare_digest(request.headers.get("x-bot-key", "").encode(), key.encode()):
        raise HTTPException(403, "The bot routes need the BOT_KEY secret.")


def _warm_weather():
    """Fetch the forecast at start-up, so the first visitor doesn't wait for it."""
    try:
        _hourly_weather(*_plots_centre())
    except Exception as e:
        print("[health] weather warm-up skipped:", e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    hub.loop = asyncio.get_running_loop()
    database_setup()
    try:
        added = warehouse.backfill_from_lake(STREAM)
        if added:
            print(f"[warehouse] copied {added} older readings from the data lake into SQLite")
        print(f"[warehouse] {warehouse.count():,} readings stored · daily backup: {warehouse.backup().name}")
    except Exception as e:
        print("[warehouse] backfill/backup skipped:", e)
    threading.Thread(target=_warm_weather, daemon=True).start()
    gsheets.start_auto_sync()
    g = gsheets.status()
    print(f"[gsheets] {'connected' + (', auto-sync on' if g['auto'] else '') if g['connected'] else 'not connected (History tab > Google Sheets)'}")
    yield
    with hub.lock:
        if hub._buf:
            hub._flush()


app = FastAPI(title="AgriSense", lifespan=lifespan)


@app.middleware("http")
async def cache_headers(request: Request, call_next):
    """Static files are cached by browsers and any CDN in front; photos, crops and three.js for a week."""
    resp = await call_next(request)
    path = request.url.path
    if path.startswith("/static/") and "cache-control" not in resp.headers:
        long = path.startswith(("/static/photos/", "/static/crops/", "/static/three/")) or path.endswith((".png", ".webp", ".woff2"))
        resp.headers["Cache-Control"] = "public, max-age=604800" if long else "public, max-age=3600"
    return resp


@app.get("/api/health")
def api_health():
    """Is the server up, which database it uses, and how many field-book records it holds."""
    try:
        return {"ok": True, "db": db.mode(), "records": db.count(), "sign_in_required": _locked()}
    except Exception as e:
        raise HTTPException(503, f"database not reachable: {e}")


@app.post("/api/auth/login")
def auth_login(request: Request, body: dict = Body(...)):
    try:
        r = auth.login(str(body.get("username") or ""), str(body.get("password") or ""), _addr(request))
    except auth.TooManyAttempts as e:
        raise HTTPException(429, str(e), headers={"Retry-After": str(e.wait_s)})
    if not r:
        raise HTTPException(401, "Wrong user name or password.")
    return _signed_in(request, r)


@app.post("/api/auth/signup")
def auth_signup(request: Request, body: dict = Body(...)):
    """A farmer makes an account. Experts and admins are added by an admin."""
    f = {k: str(body.get(k) or "") for k in ("username", "password", "name", "village")}
    try:
        return _signed_in(request, auth.sign_up(**f, addr=_addr(request)))
    except auth.TooManyAttempts as e:
        raise HTTPException(429, str(e), headers={"Retry-After": str(e.wait_s)})
    except KeyError as e:
        raise HTTPException(409, e.args[0])
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/auth/logout")
def auth_logout():
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(COOKIE, path="/")
    return resp


@app.get("/api/auth/me")
def auth_me(request: Request):
    return {"user": _who(request), "sign_in_required": _locked()}


@app.get("/api/farmers", dependencies=[Depends(staff_required)])
def farmers_list():
    """For experts: every farmer account with its plots, open alerts and last check."""
    plots, out = {}, []
    for p in fieldbook.map_view()["plots"]:
        plots.setdefault(p["user"], []).append(p)
    for f in auth.farmers():
        mine = plots.get(f["username"], [])
        last = max((p["last"]["ts"] for p in mine if p["last"]), default=None)
        out.append(dict(username=f["username"], name=f.get("name") or f["username"], village=f.get("village") or "", plots=len(mine),
                        alerts=sum(1 for p in mine if p["last"] and p["last"]["alert"] in ("orange", "red") and p["last"]["label"] != "Healthy"),
                        pending=sum(1 for p in mine if p["last"] and p["last"]["status"] == "pending"), last_check=last))
    return out


@app.post("/api/auth/users")
def auth_add_user(body: dict = Body(...), _=Depends(admin_required)):
    """An admin adds an expert (or another admin)."""
    try:
        return auth.create_user(str(body.get("username") or ""), str(body.get("password") or ""), str(body.get("role") or "expert"))
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception:
        raise HTTPException(409, "That user name is taken.")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
(SAMPLES / "leaves").mkdir(parents=True, exist_ok=True)
app.mount("/samples", StaticFiles(directory=SAMPLES), name="samples")


_PAGE: dict = {}


@app.get("/")
def index(request: Request):
    """The page, compressed once per version. Browsers check for a new one each time (ETag), and get a short 304 if not."""
    f = STATIC / "index.html"
    m = f.stat().st_mtime_ns
    if _PAGE.get("m") != m:
        raw = f.read_bytes()
        _PAGE.update(m=m, raw=raw, gz=gzip.compress(raw, 9), etag=f'W/"{hashlib.sha256(raw).hexdigest()[:20]}"')
    head = {"Cache-Control": "no-cache", "ETag": _PAGE["etag"], "Vary": "Accept-Encoding"}
    if _PAGE["etag"].removeprefix("W/") in request.headers.get("if-none-match", ""):
        return Response(status_code=304, headers=head)
    gz = "gzip" in request.headers.get("accept-encoding", "")
    return Response(_PAGE["gz"] if gz else _PAGE["raw"], media_type="text/html; charset=utf-8",
                    headers={**head, **({"Content-Encoding": "gzip"} if gz else {})})


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return FileResponse(STATIC / "favicon.ico", media_type="image/x-icon")


@app.exception_handler(404)
async def not_found(request: Request, exc: Exception):
    """A person who opens a wrong address gets a page with a way back; the app's own calls still get JSON."""
    if "text/html" in request.headers.get("accept", ""):
        return FileResponse(STATIC / "404.html", status_code=404, media_type="text/html; charset=utf-8")
    return JSONResponse({"detail": getattr(exc, "detail", "Not Found")}, status_code=404)


@app.get("/sw.js")
def service_worker():
    """Installable phone app: the worker must be served from the root so it can look after the whole site."""
    return FileResponse(STATIC / "sw.js", media_type="text/javascript",
                        headers={"Cache-Control": "no-cache", "Service-Worker-Allowed": "/"})


@app.get("/manifest.webmanifest")
def manifest():
    return FileResponse(STATIC / "manifest.webmanifest", media_type="application/manifest+json")


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    q: asyncio.Queue = asyncio.Queue(maxsize=50)
    hub.clients.add(q)
    try:
        with hub.lock:
            hist = list(hub.history)
        # last hour for the chart in compact form; the newest reading in full for the cards
        slim = [{k: r.get(k) for k in ("ts", "air_t", "hum", "soil_t", "soil_pct", "anomaly", "flags")} for r in hist[:-1]]
        await sock.send_text(json.dumps({"type": "snapshot", "history": slim + hist[-1:], "status": hub.status()},
                                        default=float))
        while True:
            await sock.send_text(await q.get())
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        hub.clients.discard(q)


@app.get("/api/status")
def status():
    return hub.status()


@app.post("/api/calibrate", dependencies=[Depends(admin_required)])
def calibrate(body: dict = Body(...)):
    point = body.get("point")
    if point == "reset":
        hub.cal = {"dry": 1015, "wet": 350}
    elif point in ("dry", "wet"):
        if not hub.latest or hub.latest.get("soil_raw") is None:
            raise HTTPException(400, "No soil reading yet")
        hub.cal[point] = hub.latest["soil_raw"]
    else:
        raise HTTPException(400, "point must be dry, wet or reset")
    CAL_FILE.write_text(json.dumps(hub.cal))
    return hub.cal


@app.post("/api/settings")
def settings(request: Request, body: dict = Body(...)):
    if "crop" in body and body["crop"]:
        hub.crop = body["crop"]
    if "rain_24h" in body:
        hub.rain_24h = body["rain_24h"]
    u = _who(request)
    mine = not _locked() or bool(u and u["role"] in auth.STAFF)          # one shared field: a visitor's own place must not move it
    if mine and body.get("lat") is not None and body.get("lon") is not None:
        lat, lon = float(body["lat"]), float(body["lon"])
        if -90 <= lat <= 90 and -180 <= lon <= 180 and (lat, lon) != (hub.loc["lat"], hub.loc["lon"]):
            hub.loc = {"lat": round(lat, 4), "lon": round(lon, 4)}
            FIELD_FILE.write_text(json.dumps(hub.loc))
    return hub.status()


# ------------------------------------------------------------ for the n8n Telegram bot
@app.get("/api/bot/status")
def bot_status():
    """Live field status as plain JSON, for the n8n workflow (docs/n8n_agrisense_bot.json)."""
    r = hub.latest
    base = dict(source=hub.source, crop=CROP_NAMES.get(hub.crop, hub.crop.title()), location=hub.loc,
                rain_24h=hub.rain_24h, readings_stored=hub.stored + stream_rows_before)
    if not r:
        return dict(base, ok=False)
    risks = [dict(name=d["name"], level=d["level"], score=d["score"]) for d in r.get("disease_risk") or []
             if d["level"] != "Low"]
    irr = r.get("irrigation") or {}
    return dict(base, ok=True, ts=r["ts"], age_s=round(time.time() - r["t"]),
                air_t=r.get("air_t"), hum=r.get("hum"), soil_t=r.get("soil_t"), soil_pct=r.get("soil_pct"),
                dew_point=r.get("dew_point"), vpd=r.get("vpd"),
                irrigation=dict(action=irr.get("action"), reason=irr.get("reason"), target=irr.get("target")),
                risks=risks, anomaly=bool(r.get("anomaly")), anomaly_reason=r.get("anomaly_reason"),
                flags=[f for f in r.get("flags") or [] if not f.startswith("anomaly")])


BOT_FILE = ROOT / "data" / "bot.json"       # who asked for alerts, and the last alert already sent
BOT_LOCK = threading.Lock()


def _bot_state() -> dict:
    try:
        return {"subscribers": [], "last_alert_id": None, **json.loads(BOT_FILE.read_text())}
    except Exception:
        return {"subscribers": [], "last_alert_id": None}


def _bot_queue(chat_id: int, text: str):
    """A message for one chat (e.g. the expert's answer to a farmer's photo), sent by n8n's outbox poll."""
    with BOT_LOCK:
        st = _bot_state()
        st.setdefault("direct", []).append(dict(chat_id=int(chat_id), text=text[:3900]))
        BOT_FILE.write_text(json.dumps(st))


def _bot_lang(chat_id, hint: str = "", caption: str = "") -> str:
    """Language for a chat: a word in the photo caption > the chat's saved choice > Telegram's app language."""
    words = {"kn": ("kn", "kannada", "ಕನ್ನಡ"), "hi": ("hi", "hindi", "हिंदी", "हिन्दी"), "en": ("en", "english")}
    cap = (caption or "").strip().lower()
    for code, ws in words.items():
        if cap in ws or any(w in cap.split() for w in ws):
            _bot_set_lang(chat_id, code)
            return code
    saved = _bot_state().get("langs", {}).get(str(chat_id))
    if saved:
        return saved
    hint = (hint or "")[:2].lower()
    return hint if hint in i18n.LANGS else "en"


def _bot_set_lang(chat_id, lang: str):
    with BOT_LOCK:
        st = _bot_state()
        st.setdefault("langs", {})[str(chat_id)] = lang
        BOT_FILE.write_text(json.dumps(st))


@app.post("/api/bot/lang", dependencies=[Depends(bot_only)])
def bot_lang(body: dict = Body(...)):
    """/kannada, /hindi, /english from Telegram: answer this chat in that language from now on."""
    lang = {"kannada": "kn", "ಕನ್ನಡ": "kn", "kn": "kn", "hindi": "hi", "हिंदी": "hi", "hi": "hi", "english": "en", "en": "en"}.get(
        str(body.get("lang", "")).strip().lower().lstrip("/"))
    if not lang:
        raise HTTPException(400, "lang must be kannada, hindi or english")
    _bot_set_lang(body.get("chat_id"), lang)
    text = {"en": "✅ I will answer in English. Send a photo of one tomato leaf to check it.",
            "kn": "✅ ಇನ್ನು ಮುಂದೆ ಕನ್ನಡದಲ್ಲಿ ಉತ್ತರಿಸುತ್ತೇನೆ. ಪರೀಕ್ಷಿಸಲು ಒಂದು ಟೊಮೆಟೊ ಎಲೆಯ ಫೋಟೋ ಕಳುಹಿಸಿ.",
            "hi": "✅ अब मैं हिंदी में जवाब दूँगा। जाँच के लिए टमाटर की एक पत्ती की फोटो भेजें।"}[lang]
    return dict(lang=lang, text=text)


@app.post("/api/bot/subscribe", dependencies=[Depends(bot_only)])
def bot_subscribe(body: dict = Body(...)):
    """/alerts on | off from Telegram: add or remove this chat from the alert list."""
    chat = int(body.get("chat_id"))
    on = str(body.get("on", "true")).lower() not in ("false", "0", "off", "no")
    with BOT_LOCK:
        st = _bot_state()
        subs = [c for c in st["subscribers"] if c != chat] + ([chat] if on else [])
        st["subscribers"] = subs
        BOT_FILE.write_text(json.dumps(st))
    return dict(on=on, subscribers=len(subs))


@app.get("/api/bot/outbox", dependencies=[Depends(bot_only)])
def bot_outbox():
    """New alerts for the n8n workflow to send, one message per alert and subscribed chat.
    Each alert is handed out once: the pointer moves on even if nobody is subscribed."""
    with BOT_LOCK:
        st = _bot_state()
        with warehouse.connect() as con:
            top = con.execute("SELECT COALESCE(MAX(id), 0) FROM alerts").fetchone()[0]
            if st["last_alert_id"] is None:                    # first run: don't send old alerts
                rows = []
            else:
                rows = [dict(r) for r in con.execute("SELECT * FROM alerts WHERE id > ? ORDER BY id LIMIT 20",
                                                     (st["last_alert_id"],))]
        if st["last_alert_id"] != top:
            st["last_alert_id"] = top
            BOT_FILE.write_text(json.dumps(st))
    icon = {"critical": "🔴", "warning": "🟠", "info": "🟢"}
    msgs = [dict(chat_id=c, text=f"{icon.get(a['level'], '•')} {a['title']}\n{a['message']}\n🕒 {a['ts'][11:16]}")
            for a in rows for c in st["subscribers"]]
    with BOT_LOCK:                                      # answers for one farmer (expert reviews)
        st = _bot_state()
        direct, st["direct"] = st.get("direct", []), []
        if direct:
            BOT_FILE.write_text(json.dumps(st))
    return dict(messages=msgs + direct)


@app.get("/api/bot/report", dependencies=[Depends(bot_only)])
def bot_report():
    """Numbers for the morning report: yesterday, today so far, alerts in the last 24 h and the live status."""
    from datetime import timedelta
    today = datetime.now().date()
    yday = today - timedelta(days=1)
    days = {d["date"]: d for d in warehouse.daily_summary(start=str(yday))}
    since = (datetime.now() - timedelta(hours=24)).strftime("%Y-%m-%d %H:%M:%S")
    with warehouse.connect() as con:
        alerts = [dict(r) for r in con.execute("SELECT kind, COUNT(*) AS n FROM alerts WHERE ts >= ? "
                                                "GROUP BY kind ORDER BY n DESC", (since,))]
        scans = con.execute("SELECT COUNT(*) FROM leaf_scans WHERE ts >= ?", (since,)).fetchone()[0]
    return dict(date=str(today), yesterday=days.get(str(yday)), today=days.get(str(today)),
                alerts_24h=alerts, leaf_scans_24h=scans, live=bot_status(),
                location=hub.loc, subscribers=_bot_state()["subscribers"])


@app.post("/api/bot/leaf", dependencies=[Depends(bot_only)])
async def bot_leaf(file: UploadFile = File(...), chat_id: int | None = Form(None), lang_code: str = Form(""),
                   caption: str = Form("")):
    """A leaf photo sent to the Telegram bot: the crop-health engine's answer in the farmer's language
    (text), a picture (the photo next to its symptom map), and a report in the expert queue."""
    import base64
    if "leaf_model" not in M:
        raise HTTPException(503, "Leaf model not loaded")
    try:
        img = _open_photo(await file.read())
        img.load()
    except Exception:
        raise HTTPException(400, "Not an image")
    img = _square(img).convert("RGB")
    d = _diagnose(img)
    best, top = d["top"][0], d["top"]
    # crop-health engine: same path as the dashboard check, weather at the field location
    text, rid = None, None
    try:
        lang = _bot_lang(chat_id, lang_code, caption)
        ev = _photo_evidence(img)
        hourly, wsrc, now = _hourly_weather(hub.loc["lat"], hub.loc["lon"])
        sensor = {k: hub.latest.get(k) for k in ("air_t", "hum", "soil_pct", "soil_t")} if hub.latest and hub.source == "arduino" else None
        nb = fieldbook.neighbour_pressure(hub.loc["lat"], hub.loc["lon"])
        res = risk.assess(ev["probs"], ev["quality"], risk.weather_features(hourly, now), None, [], None, sensor,
                          temperature=risk.load_temperature(), neighbour_pressure=nb, stab=ev["stab"])
        res.update(weather_source=wsrc, nearby=nb, lesion=dict(pct=ev["sev"]["pct"], level=ev["sev"]["level"]))
        res["progress"] = fieldbook.compare(fieldbook.previous_report(None, chat_id=chat_id), res, None) if chat_id else None
        rid = fieldbook.add_report(dict(source="telegram", observations=[], thumb=ev["thumb"], result=res, chat_id=chat_id, lang=lang,
                                        parent_id=(res["progress"] or {}).get("before", {}).get("id")))
        foot = {"en": f"Report #{rid}" + (" · an expert will check it and reply here" if res["needs_expert"] else ""),
                "kn": f"ವರದಿ #{rid}" + (" · ತಜ್ಞರು ಪರಿಶೀಲಿಸಿ ಇಲ್ಲಿ ಉತ್ತರಿಸುತ್ತಾರೆ" if res["needs_expert"] else ""),
                "hi": f"रिपोर्ट #{rid}" + (" · विशेषज्ञ जाँचकर यहीं जवाब देंगे" if res["needs_expert"] else "")}[lang]
        text = i18n.advisory(res, lang, None, progress=res.get("progress")) + "\n" + foot
        _ph_check(res, "telegram", True)
    except Exception as e:
        print("[bot] crop-health check failed, sending the basic answer:", e)
    try:
        warehouse.insert_leaf_scans([_scan_row(d, img, "telegram", file.filename or "telegram.jpg")])
    except Exception as e:
        print("[leaf] could not store scan:", e)
    side = 360                                           # photo | photo with the symptom map
    photo = img.resize((side, side), Image.BILINEAR)
    mapped = photo.copy()
    if d["severity"].get("overlay"):
        over = Image.open(io.BytesIO(base64.b64decode(d["severity"]["overlay"].split(",", 1)[1]))).convert("RGBA")
        mapped.paste(over.resize((side, side), Image.NEAREST), (0, 0), over.resize((side, side), Image.NEAREST))
    pic = Image.new("RGB", (side * 2 + 12, side), (255, 255, 255))
    pic.paste(photo, (0, 0))
    pic.paste(mapped, (side + 12, 0))
    buf = io.BytesIO()
    pic.save(buf, "JPEG", quality=85)
    met = M.get("leaf_model_metrics", {})
    recall = next((c["recall"] for c in met.get("per_class", []) if c["label"] == best["label"]), None)
    sev = d["severity"]
    return dict(label=best["label"], confidence=best["p"],
                second=dict(label=top[1]["label"], p=top[1]["p"]) if len(top) > 1 else None,
                severity=dict(pct=sev["pct"], level=sev["level"], parts=[p for p in sev["parts"] if p["pct"] >= 1]),
                info=LEAF_INFO.get(best["label"], {}), recall=recall, model=met.get("chosen"), ms=d["ms"],
                image_b64=base64.b64encode(buf.getvalue()).decode(), text=text, report_id=rid)


@app.get("/api/history.csv")
def history_csv():
    with hub.lock:
        hist = list(hub.history)
    buf = io.StringIO()
    cols = ["ts", "source", "air_t", "hum", "soil_t", "soil_raw", "soil_pct", "dew_point", "vpd"]
    pd.DataFrame(hist, columns=cols).to_csv(buf, index=False)
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=sensor_readings.csv"})


# ------------------------------------------------------------ warehouse (SQLite)
@app.get("/api/warehouse")
def warehouse_rows(start: str | None = None, end: str | None = None, source: str | None = None,
                   anomalies: bool = False, limit: int = 50, offset: int = 0):
    total, rows = warehouse.query(start, end, source or None, anomalies, min(max(limit, 1), 500), max(offset, 0))
    return dict(total=total, rows=rows)


@app.get("/api/warehouse/stats")
def warehouse_stats(start: str | None = None, end: str | None = None, source: str | None = None):
    return warehouse.stats(start, end, source or None)


@app.get("/api/warehouse.csv")
def warehouse_csv(start: str | None = None, end: str | None = None, source: str | None = None,
                  anomalies: bool = False):
    from fastapi.responses import StreamingResponse

    def gen():
        cols = ["id"] + warehouse.READING_COLS
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(cols)
        for r in warehouse.iter_rows(start, end, source or None, anomalies):
            w.writerow([r[c] for c in cols])
            if buf.tell() > 64_000:
                yield buf.getvalue(); buf.seek(0); buf.truncate()
        yield buf.getvalue()
    name = f"agrisense_readings_{start or 'all'}_{end or 'now'}.csv".replace(":", "")
    return StreamingResponse(gen(), media_type="text/csv",
                             headers={"Content-Disposition": f"attachment; filename={name}"})


# ------------------------------------------------------------ alerts
# ------------------------------------------------------------ Google Sheets export
@app.get("/api/gsheets")
def gsheets_status():
    return gsheets.status()


@app.get("/api/gsheets/script")
def gsheets_script():
    return Response(gsheets.script_text(), media_type="text/plain")


@app.post("/api/gsheets/connect", dependencies=[Depends(admin_required)])
def gsheets_connect(body: dict = Body(...)):
    try:
        return gsheets.connect(body.get("url", ""))
    except Exception as e:
        raise HTTPException(400, str(e))


@app.post("/api/gsheets/disconnect", dependencies=[Depends(admin_required)])
def gsheets_disconnect():
    gsheets.disconnect()
    return gsheets.status()


@app.post("/api/gsheets/export", dependencies=[Depends(admin_required)])
def gsheets_export(body: dict = Body(default={})):
    try:
        return gsheets.export(body.get("start") or None, body.get("end") or None,
                              body.get("source") or None, bool(body.get("anomalies")))
    except Exception as e:
        raise HTTPException(400, str(e))


@app.post("/api/gsheets/auto", dependencies=[Depends(admin_required)])
def gsheets_auto(body: dict = Body(...)):
    gsheets.set_auto(bool(body.get("on")))
    return gsheets.status()


@app.get("/api/alerts")
def alerts_list(limit: int = 30):
    return dict(alerts=warehouse.recent_alerts(min(limit, 200)),
                channels=hub.notifier.channel_status() if hub.notifier else None)


@app.post("/api/alerts/telegram", dependencies=[Depends(admin_required)])
def telegram_connect(body: dict = Body(...)):
    try:
        ch = hub.notifier.connect_telegram(str(body.get("token") or ""))
    except ValueError as e:
        raise HTTPException(400, str(e))
    print(f"[alerts] telegram: connected to @{ch['telegram_bot']} - send /start to it")
    return ch


@app.post("/api/alerts/telegram/disconnect", dependencies=[Depends(admin_required)])
def telegram_disconnect():
    try:
        return hub.notifier.disconnect_telegram()
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/alerts/n8n", dependencies=[Depends(admin_required)])
def n8n_connect(body: dict = Body(...)):
    try:
        ch = hub.notifier.connect_n8n(str(body.get("url") or ""))
    except ValueError as e:
        raise HTTPException(400, str(e))
    print(f"[alerts] n8n: connected to {ch['n8n_url']}")
    return ch


@app.post("/api/alerts/n8n/disconnect", dependencies=[Depends(admin_required)])
def n8n_disconnect():
    try:
        return hub.notifier.disconnect_n8n()
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/alerts/n8n/workflow")
def n8n_workflow():
    from agrisense.alerts import N8N_WORKFLOW
    return FileResponse(N8N_WORKFLOW, media_type="application/json", filename="AgriSense_n8n_workflow.json")


@app.post("/api/alerts/test", dependencies=[Depends(admin_required)])
def alerts_test():
    a = hub.notifier.raise_alert("test", "info", "Test alert",
                                 "AgriSense alerts are working. You'll get messages like this when the field needs attention.",
                                 force=True)
    return a


# ------------------------------------------------------------ crop advisor
@app.get("/api/crop/meta")
def crop_meta():
    m = M.get("crop_model_metrics", {})
    return dict(ranges=m.get("ranges"), crops=[dict(id=c, name=CROP_NAMES.get(c, c.title()))
                                                 for c in m.get("labels", [])])


@app.post("/api/predict/crop")
def predict_crop(body: dict = Body(...)):
    if "crop_model" not in M:
        raise HTTPException(503, "Crop model not loaded")
    lt = hub.latest or {}
    vals = {
        "N": float(body["N"]), "P": float(body["P"]), "K": float(body["K"]),
        "temperature": float(body.get("temperature") or lt.get("air_t") or 25),
        "humidity": float(body.get("humidity") or lt.get("hum") or 70),
        "ph": float(body["ph"]), "rainfall": float(body["rainfall"]),
    }
    X = pd.DataFrame([vals])[CROP_FEATURES]
    proba = sk(M["crop_model"].predict_proba, X)[0]
    classes = M["crop_model"].classes_
    order = np.argsort(proba)[::-1]
    # "what-if" analysis for every crop: move one condition at a time to that crop's typical value
    # and see how much the model's vote for the crop changes. One batched call, 22 x 7 rows.
    rows = []
    for c in classes:
        for f in CROP_FEATURES:
            v = dict(vals); v[f] = float(M["crop_profile"].loc[c, f]); rows.append(v)
    what_if = sk(M["crop_model"].predict_proba, pd.DataFrame(rows)[CROP_FEATURES]).reshape(len(classes), len(CROP_FEATURES), -1)
    # "soil fit": your N, P, K and pH, with the weather each crop normally grows in (used for rotation,
    # because next season's weather will differ from today's)
    soil_rows = [{**vals, **{f: float(M["crop_profile"].loc[c, f]) for f in ("temperature", "humidity", "rainfall")}} for c in classes]
    soil_fit = sk(M["crop_model"].predict_proba, pd.DataFrame(soil_rows)[CROP_FEATURES])
    allc = []
    for i in order:
        c = classes[i]
        t = dict(id=c, name=CROP_NAMES.get(c, c.title()), p=round(float(proba[i]), 3))
        t["profile"] = M["crop_profile"].loc[c].to_dict()
        t["lo"], t["hi"] = M["crop_lo"].loc[c].to_dict(), M["crop_hi"].loc[c].to_dict()
        t["in_range"] = sum(t["lo"][f] <= vals[f] <= t["hi"][f] for f in CROP_FEATURES)
        t["fertilizer"] = rules.fertilizer_advice(c, vals["N"], vals["P"], vals["K"])
        t["soil_fit"] = round(float(soil_fit[i, i]), 3)
        t["drivers"] = sorted(({"feature": f, "to": t["profile"][f], "gain": round(float(what_if[i, j, i] - proba[i]), 3)}
                               for j, f in enumerate(CROP_FEATURES)), key=lambda d: -d["gain"])
        allc.append(t)
    top = allc[:5]
    best = top[0]
    return dict(input=vals, top=top, all=allc, profile=best["profile"], fertilizer=best["fertilizer"], features=CROP_FEATURES)


# ------------------------------------------------------------ yield
@app.get("/api/yield/options")
def yield_options(state: str | None = None, district: str | None = None, crop: str | None = None):
    meta = M["yield_meta"]
    if not state:
        return sorted(meta)
    if not district:
        return sorted(meta.get(state, {}))
    if not crop:
        return sorted(meta.get(state, {}).get(district, {}))
    seasons = meta.get(state, {}).get(district, {}).get(crop, {})
    return [dict(season=s, mean=v[0], median_area=v[1], n=v[2]) for s, v in seasons.items()]


@app.get("/api/yield/district")
def yield_district(state: str, district: str):
    """Every crop recorded in a district: typical area and average yield (for the 'what this district grows' panel)."""
    out = []
    for crop, seasons in M["yield_meta"].get(state, {}).get(district, {}).items():
        area = sum(v[1] for v in seasons.values())
        best = max(seasons.items(), key=lambda kv: kv[1][1])          # main season = largest area
        out.append(dict(crop=crop, area=area, season=best[0], mean=best[1][0], n=best[1][2]))
    return sorted(out, key=lambda d: -d["area"])


@app.post("/api/predict/yield")
def predict_yield(body: dict = Body(...)):
    state, district, crop, season = body["state"], body["district"], body["crop"], body["season"]
    area = float(body.get("area_ha", 100))
    year = int(body.get("year", 2016))
    hist = M["yield_hist"]
    try:
        series = hist.loc[(district, crop, season)]
    except KeyError:
        series = pd.Series(dtype=float)
    past = series[series.index < year]
    row = {"State_Name": state, "District_Name": district, "Crop": crop, "Season": season,
           "District_Crop": f"{district}|{crop}", "Crop_Year": year, "log_area": math.log1p(area),
           "prev_yield": float(past.iloc[-1]) if len(past) and past.index[-1] >= year - 3 else np.nan,
           "avg3_yield": float(past.iloc[-3:].mean()) if len(past) else np.nan}
    met = M["yield_model_metrics"]
    feats = met.get("features", YIELD_FEATURES)
    normal = M["weather_normals"].get(f"{state}|{season}") if met.get("uses_weather") else None
    rain_pct = float(body.get("rain_pct", 0))       # season rainfall vs normal, %
    temp_delta = float(body.get("temp_delta", 0))   # season temperature vs normal, °C

    def with_weather(rp, td):
        r = dict(row)
        if normal:
            r.update(rain_mm=normal[0] * (1 + rp / 100), temp_c=normal[1] + td, rain_anom_pct=rp, temp_anom=td)
        elif met.get("uses_weather"):
            r.update(rain_mm=np.nan, temp_c=np.nan, rain_anom_pct=np.nan, temp_anom=np.nan)
        return r

    X = pd.DataFrame([with_weather(rain_pct, temp_delta)])[feats]
    pred = float(np.expm1(sk(M["yield_model"].predict, X)[0]))
    weather = None
    if normal:
        steps = [-50, -40, -30, -20, -10, 0, 10, 20, 30, 40, 50]
        Xs = pd.DataFrame([with_weather(p, temp_delta) for p in steps])[feats]
        weather = dict(rain_normal_mm=round(normal[0]), temp_normal_c=round(normal[1], 1),
                       rain_mm=round(normal[0] * (1 + rain_pct / 100)), temp_c=round(normal[1] + temp_delta, 1),
                       rain_pct=rain_pct, temp_delta=temp_delta,
                       sensitivity=[dict(rain_pct=p, yield_t_ha=round(float(v), 3))
                                    for p, v in zip(steps, np.expm1(sk(M["yield_model"].predict, Xs)))])
    mae = met["median_ape_pct"] / 100
    return dict(yield_t_ha=round(pred, 3), production_t=round(pred * area, 1), area_ha=area, year=year,
                band=[round(pred * (1 - mae), 3), round(pred * (1 + mae), 3)],
                history=[dict(year=int(y), yield_t_ha=float(v)) for y, v in series.items()],
                hist_mean=round(float(series.mean()), 3) if len(series) else None,
                uses_weather=bool(met.get("uses_weather")), weather=weather,
                model=dict(r2=met.get("r2"), baseline_r2=met.get("baseline_r2"), mae_t_ha=met.get("mae_t_ha"),
                           median_ape_pct=met.get("median_ape_pct"), split=met.get("split"), n_train=met.get("n_train"),
                           crop=next((c for c in met.get("per_crop", []) if c.get("crop") == crop), None)))


# ------------------------------------------------------------ leaf disease
@app.get("/api/leaf/samples")
def leaf_samples():
    d = SAMPLES / "leaves"
    return sorted(f.name for f in d.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))


LEAF_SYMPTOMS = ["green", "yellow", "brown", "dark", "pale"]      # feature columns f57-f61 (see leaf_features.extract)


def _open_photo(data: bytes, side: int = 1280) -> Image.Image:
    """Open an uploaded photo at a working size. Every step after this uses 256 px or less, and a
    full 12 MP phone photo needs about 250 MB of memory, too much for a 512 MB free host."""
    img = Image.open(io.BytesIO(data))
    img.draft("RGB", (side, side))          # JPEG: decode small straight away (no-op for other formats)
    img.thumbnail((side, side), Image.BILINEAR)
    return img


def _square(img: Image.Image) -> Image.Image:
    w, h = img.size                       # centre-crop to square like PlantVillage photos
    s = min(w, h)
    return img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))


def _thumb(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").resize((120, 120), Image.BILINEAR).save(buf, "JPEG", quality=70)
    return buf.getvalue()


def _diagnose(img: Image.Image, overlay: bool = True) -> dict:
    t0 = time.time()
    feats = extract(img)                  # colour measurements, used for the explanation panel (and by the SVM fallback)
    mdl = M["leaf_model"]
    proba = mdl.predict_proba(img) if hasattr(mdl, "sess") else mdl.predict_proba(feats.reshape(1, -1))[0]
    classes = M["leaf_model"].classes_
    order = np.argsort(proba)[::-1][:3]
    top = [dict(label=classes[i], p=round(float(proba[i]), 3)) for i in order]
    sev = symptom_map(img) if overlay else symptom_map(img, size=128, with_overlay=False)
    return dict(top=top, severity=sev, ms=round((time.time() - t0) * 1000),
                pixels={k: round(float(v) * 100, 1) for k, v in zip(LEAF_SYMPTOMS, feats[57:62])})


def _scan_row(d: dict, img: Image.Image, source: str, name: str) -> dict:
    t = d["top"]
    return dict(ts=datetime.now().strftime("%Y-%m-%d %H:%M:%S"), source=source, file=name, label=t[0]["label"],
                confidence=t[0]["p"], second_label=t[1]["label"] if len(t) > 1 else None, second_p=t[1]["p"] if len(t) > 1 else None,
                severity_pct=d["severity"]["pct"], severity=d["severity"]["level"], ms=d["ms"], thumb=_thumb(img))


@app.post("/api/predict/leaf")
async def predict_leaf(file: UploadFile = File(...), source: str = Form("upload")):
    if "leaf_model" not in M:
        raise HTTPException(503, "Leaf model not loaded")
    try:
        img = _open_photo(await file.read())
        img.load()
    except Exception:
        raise HTTPException(400, "Not an image")
    img = _square(img)
    d = _diagnose(img)
    best = d["top"][0]["label"]
    met = M.get("leaf_model_metrics", {})
    labels = met.get("labels", [])
    recall = next((c["recall"] for c in met.get("per_class", []) if c["label"] == best), None)
    confused = None
    if best in labels and met.get("confusion"):           # which class the model most often mixes this one up with
        row = met["confusion"][labels.index(best)]
        j = max((k for k in range(len(row)) if k != labels.index(best)), key=lambda k: row[k])
        if row[j]:
            confused = dict(label=labels[j], n=row[j], of=sum(row))
    prof = M.get("leaf_profile", {})
    scan_id = None
    try:
        scan_id = warehouse.insert_leaf_scans([_scan_row(d, img, source, file.filename or "photo")])[0]
    except Exception as e:
        print("[leaf] could not store scan:", e)
    return dict(**d, info=LEAF_INFO.get(best, {}), scan_id=scan_id, confused=confused,
                profile=dict(predicted=prof.get(best), healthy=prof.get("Healthy")),
                model=dict(accuracy=met.get("holdout_accuracy"), recall=recall, name=met.get("chosen"), images=met.get("dataset")))


@app.post("/api/predict/leaf/batch")
async def predict_leaf_batch(files: list[UploadFile] = File(...), source: str = Form("survey")):
    """Field survey: diagnose many photos at once, spread over worker threads (the 'map' step of MapReduce),
    then summarise (the 'reduce' step)."""
    if "leaf_model" not in M:
        raise HTTPException(503, "Leaf model not loaded")
    from concurrent.futures import ThreadPoolExecutor
    imgs = []
    for f in files[:200]:
        try:
            im = _open_photo(await f.read()); im.load(); imgs.append((f.filename or "photo", _square(im)))
        except Exception:
            imgs.append((f.filename or "photo", None))
    workers = max(2, min(8, (os.cpu_count() or 2)))
    t0 = time.time()

    def work(item):
        name, im = item
        if im is None:
            return dict(file=name, error="not an image")
        d = _diagnose(im, overlay=False)
        return dict(file=name, **d, row=_scan_row(d, im, source, name))
    with ThreadPoolExecutor(workers) as pool:
        out = list(pool.map(work, imgs))
    secs = time.time() - t0
    ok = [r for r in out if "error" not in r]
    ids = warehouse.insert_leaf_scans([r.pop("row") for r in ok]) if ok else []
    for r, i in zip(ok, ids):
        r["scan_id"] = i
    counts = {}
    for r in ok:
        counts[r["top"][0]["label"]] = counts.get(r["top"][0]["label"], 0) + 1
    infected = sum(n for k, n in counts.items() if k != "Healthy")
    return dict(results=out, seconds=round(secs, 2), workers=workers, images=len(ok),
                per_second=round(len(ok) / secs, 1) if secs else None, counts=counts,
                infected_pct=round(infected / len(ok) * 100, 1) if ok else 0,
                avg_severity=round(sum(r["severity"]["pct"] for r in ok) / len(ok), 1) if ok else 0)


@app.get("/api/leaf/scans")
def leaf_scans(n: int = 12):
    return warehouse.recent_leaf_scans(min(max(n, 1), 100))


@app.get("/api/leaf/scans/{scan_id}/thumb")
def leaf_scan_thumb(scan_id: int):
    b = warehouse.leaf_thumb(scan_id)
    if not b:
        raise HTTPException(404, "No such scan")
    return Response(b, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})


@app.get("/api/leaf/scans.csv")
def leaf_scans_csv():
    from fastapi.responses import StreamingResponse
    cols = ["id"] + [c for c in warehouse.LEAF_COLS if c != "thumb"]

    def gen():
        buf = io.StringIO(); w = csv.writer(buf); w.writerow(cols)
        for r in warehouse.iter_leaf_scans():
            w.writerow([r[c] for c in cols]); yield buf.getvalue(); buf.seek(0); buf.truncate()
        yield buf.getvalue()
    return StreamingResponse(gen(), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=leaf_scans.csv"})


@app.get("/api/leaf/model")
def leaf_model_info():
    met = M.get("leaf_model_metrics", {})
    return {k: met.get(k) for k in ("labels", "confusion", "per_class", "comparison", "holdout_accuracy", "chosen", "dataset", "features")}


def symptom_map(img: Image.Image, size: int = 256, with_overlay: bool = True) -> dict:
    """Colour each leaf pixel that is not healthy green (yellowing, brown lesions, dark necrosis,
    pale/powdery spots) so the page can overlay it on the photo, and measure how much of the leaf is affected."""
    import base64
    from skimage.color import rgb2hsv
    from agrisense.leaf_features import leaf_mask
    rgb = np.asarray(img.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0
    from scipy.ndimage import binary_erosion, binary_fill_holes
    m = binary_fill_holes(leaf_mask(rgb))
    inner = binary_erosion(m, iterations=5)      # ignore the leaf's outline, where shadows look like dark spots
    hsv = rgb2hsv(rgb)
    hd, sat, val = hsv[..., 0] * 360, hsv[..., 1], hsv[..., 2]
    classes = {
        "yellowing": inner & (hd >= 40) & (hd < 70) & (sat > 0.3),
        "brown lesions": inner & (hd >= 10) & (hd < 40) & (val < 0.65),
        "dark necrosis": inner & (val < 0.25),
        "pale spots": inner & (sat < 0.25) & (val > 0.7),
    }
    colours = {"yellowing": (255, 212, 59), "brown lesions": (232, 89, 12), "dark necrosis": (201, 42, 42), "pale spots": (77, 171, 247)}
    over = np.zeros((size, size, 4), dtype=np.uint8)
    leaf_px = max(1, int(m.sum()))
    parts, hit = [], np.zeros_like(m)
    for k, mk in classes.items():
        mk = mk & ~hit                      # each pixel counted once
        hit |= mk
        over[mk] = (*colours[k], 200)
        parts.append(dict(kind=k, pct=round(float(mk.sum()) / leaf_px * 100, 1), color="#%02x%02x%02x" % colours[k]))
    pct = round(float(hit.sum()) / leaf_px * 100, 1)
    overlay_uri = None
    if with_overlay:
        buf = io.BytesIO()
        Image.fromarray(over, "RGBA").save(buf, "PNG", optimize=True)
        overlay_uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    level = "none" if pct < 3 else "mild" if pct < 12 else "moderate" if pct < 30 else "severe"
    return dict(pct=pct, level=level, parts=parts, leaf_pct=round(float(m.mean()) * 100, 1),
                overlay=overlay_uri)


# ============================================================ crop health (early warning)
from agrisense import fieldbook, i18n, risk  # noqa: E402

WX_CACHE: dict = {}
WX_KEEP = 200
WX_DIR = ROOT / "data" / "raw" / "weather_cache"
WX_BUSY: set = set()
WX_LOCK = threading.Lock()


def _hourly_weather(lat: float, lon: float, scenario: str | None = None) -> tuple[list[dict], str, datetime]:
    """Hourly temperature, humidity and rain: 3 days back and 3 ahead.

    Order: demo scenario if asked -> Open-Meteo (cached 1 h, kept on disk for offline use) -> the sensor stream."""
    if scenario in risk.SCENARIOS:
        return risk.scenario_hourly(scenario), f"Demo weather: {risk.SCENARIOS[scenario]['label']}", datetime.now()
    key = f"{lat:.2f},{lon:.2f}"
    hit = WX_CACHE.get(key)
    if hit and time.time() - hit[0] < 3600:
        return hit[1], hit[2], hit[3]
    if hit and time.time() - hit[0] < 3 * 3600 and hit[2].startswith("Open-Meteo (live)"):
        if key not in WX_BUSY:                 # up to 3 h old: answer now, fetch the new forecast behind it
            WX_BUSY.add(key)
            threading.Thread(target=_fetch_weather, args=(lat, lon, key), daemon=True).start()
        return hit[1], hit[2], hit[3]
    with WX_LOCK:                              # two screens asking at once share one download
        hit = WX_CACHE.get(key)
        if hit and time.time() - hit[0] < 3600:
            return hit[1], hit[2], hit[3]
        return _fetch_weather(lat, lon, key)


def src_live(src: str) -> bool:
    return src.startswith("Open-Meteo (live)")


WX_SENT: dict = {}          # forecasts a visitor's own browser fetched, used only for that visitor's requests


def _sent_weather(js: dict) -> tuple[list[dict], str, datetime]:
    """Check a forecast that came from a browser before using it. Raises ValueError when it is not one."""
    from datetime import timezone, timedelta as _td
    h, offset = js.get("hourly"), js.get("utc_offset_seconds", 0)
    if not isinstance(h, dict) or not isinstance(offset, int) or abs(offset) > 14 * 3600:
        raise ValueError("not a forecast")
    limits = dict(temperature_2m=(-60, 60), relative_humidity_2m=(0, 100), precipitation=(0, 500), wind_speed_10m=(0, 400))
    times = h.get("time")
    if not isinstance(times, list) or not 24 <= len(times) <= 240:
        raise ValueError("wrong number of hours")
    clean = dict(time=[datetime.fromisoformat(str(t)[:16]).isoformat(timespec="minutes") for t in times])
    for k, (lo, hi) in limits.items():
        v = h.get(k)
        if not isinstance(v, list) or len(v) != len(times):
            raise ValueError(f"{k} is missing")
        if any(x is not None and (isinstance(x, bool) or not isinstance(x, (int, float)) or not lo <= x <= hi) for x in v):
            raise ValueError(f"{k} is out of range")
        clean[k] = v
    now = datetime.now(timezone.utc).replace(tzinfo=None) + _td(seconds=offset)
    if not clean["time"][0] <= now.isoformat() <= clean["time"][-1]:
        raise ValueError("not today's forecast")
    return risk.hourly_from_open_meteo(dict(hourly=clean)), "Open-Meteo (live), loaded by your browser", now


def _fetch_weather(lat: float, lon: float, key: str) -> tuple[list[dict], str, datetime]:
    disk = WX_DIR / f"hourly_{key.replace(',', '_')}.json"
    try:
        import urllib.request
        u = (f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
             "&hourly=temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m&past_days=3&forecast_days=4&timezone=auto")
        with urllib.request.urlopen(u, timeout=8) as r:
            js = json.loads(r.read())
        WX_DIR.mkdir(parents=True, exist_ok=True)
        disk.write_text(json.dumps(js))
        src = "Open-Meteo (live)"
    except Exception as e:
        js = None
        if disk.exists() and time.time() - disk.stat().st_mtime < 86400:
            js = json.loads(disk.read_text())
            src = "Open-Meteo (saved copy, internet unavailable)"
        else:
            print("[health] weather unavailable:", e)
    if js:
        from datetime import timezone, timedelta as _td
        now = datetime.now(timezone.utc).replace(tzinfo=None) + _td(seconds=js.get("utc_offset_seconds", 0))
        out = (risk.hourly_from_open_meteo(js), src, now)
    else:
        hist = warehouse.hourly_means(72, source="arduino")
        out = (hist, "Field sensor history only (no forecast)" if hist else "No weather data (offline and no sensor history)", datetime.now())
    # a failed download is tried again after 10 minutes, not after an hour
    WX_CACHE[key] = (time.time() - (0 if src_live(out[1]) else 3000), *out)
    if len(WX_CACHE) > WX_KEEP:                             # places come from visitors now: keep the newest ones only
        for k in sorted(WX_CACHE, key=lambda k: WX_CACHE[k][0])[:WX_KEEP // 4]:
            WX_CACHE.pop(k, None)
            (WX_DIR / f"hourly_{k.replace(',', '_')}.json").unlink(missing_ok=True)
    WX_BUSY.discard(key)
    return out


def _image_probs(img: Image.Image) -> list[float]:
    mdl = M["leaf_model"]
    if hasattr(mdl, "sess"):
        p = mdl.predict_proba(img)
    else:
        p = sk(mdl.predict_proba, extract(img).reshape(1, -1))[0]
    by = dict(zip(list(mdl.classes_), p))
    return [float(by.get(l, 0.0)) for l in risk.LABELS]


def _photo_evidence(img: Image.Image) -> dict:
    """Everything the engine needs from one photo: quality check, model probabilities on the photo and
    four variations (stability check), a 256 px copy to store, and the damaged-area map."""
    img = _square(img.convert("RGB"))
    vp = [_image_probs(v) for v in risk.tta_views(img)]
    buf = io.BytesIO()
    img.resize((256, 256), Image.BILINEAR).save(buf, "JPEG", quality=82)
    return dict(img=img, quality=risk.image_quality(img), probs=vp[0], stab=risk.stability(vp),
                thumb=buf.getvalue(), sev=symptom_map(img))


@app.get("/api/health/eval")
def health_eval():
    """Evaluation results from pipeline/06_evaluate_crop_health.py (empty if it has not been run)."""
    f = MODELS / "crop_health_eval.json"
    if not f.exists():
        raise HTTPException(404, "Run python pipeline/06_evaluate_crop_health.py first")
    return json.loads(f.read_text())


@app.get("/api/health/eval.md")
def health_eval_md():
    f = ROOT / "docs" / "evaluation.md"
    if not f.exists():
        raise HTTPException(404, "Run python pipeline/06_evaluate_crop_health.py first")
    return Response(f.read_text(), media_type="text/markdown", headers={"Content-Disposition": "attachment; filename=crop_health_evaluation.md"})


@app.get("/api/health/meta")
def health_meta():
    return dict(observations={k: v[0] for k, v in risk.OBSERVATIONS.items()}, patterns=risk.PATTERNS,
                stages=risk.STAGES, labels=risk.LABELS, abiotic=risk.ABIOTIC,
                scenarios={k: v["label"] for k, v in risk.SCENARIOS.items()},
                temperature=risk.load_temperature())


@app.get("/api/plots")
def plots_list(request: Request):
    return fieldbook.list_plots(scope_of(request))


MAX_FARMER_PLOTS = 30


def _farmer_plot(body: dict) -> dict:
    """What a farmer may set on a plot, checked. The sensor node and demo flags stay with the staff."""
    out = {k: str(body[k] or "").strip()[:60] or None for k in ("name", "village", "planted", "stage", "owner", "lang", "crop") if k in body}
    if out.get("stage") and out["stage"] not in risk.STAGES:
        raise HTTPException(400, "Unknown growth stage")
    for k, lo, hi in (("lat", -90, 90), ("lon", -180, 180), ("area_acres", 0, 10000)):
        if k in body:
            try:
                out[k] = None if body[k] in (None, "") else float(body[k])
            except (TypeError, ValueError):
                raise HTTPException(400, f"{k} must be a number")
            if out[k] is not None and not lo <= out[k] <= hi:
                raise HTTPException(400, f"{k} is out of range")
    return {k: v for k, v in out.items() if v is not None or k not in ("lang", "crop")}


@app.post("/api/plots")
def plots_add(body: dict = Body(...), user=Depends(member_required)):
    if not str(body.get("name") or "").strip():
        raise HTTPException(400, "Plot name is required")
    if user and user["role"] == "farmer":
        if len(fieldbook.list_plots({"user": user["username"]})) >= MAX_FARMER_PLOTS:
            raise HTTPException(400, f"An account can have up to {MAX_FARMER_PLOTS} plots.")
        p = _farmer_plot(body)
        p["owner"] = p.get("owner") or user["name"]
        return fieldbook.get_plot(fieldbook.add_plot(p, user["username"]))
    return fieldbook.get_plot(fieldbook.add_plot(body))


@app.post("/api/plots/{pid}")
def plots_update(pid: int, body: dict = Body(...), user=Depends(member_required)):
    farmer = user and user["role"] == "farmer"
    if not fieldbook.get_plot(pid, {"user": user["username"]} if farmer else {}):
        raise HTTPException(404, "No such plot")
    if farmer and "name" in body and not str(body["name"] or "").strip():
        raise HTTPException(400, "Plot name is required")
    fieldbook.update_plot(pid, _farmer_plot(body) if farmer else body)
    return fieldbook.get_plot(pid)


@app.post("/api/health/assess")
async def health_assess(request: Request, file: UploadFile | None = File(None), plot_id: int | None = Form(None),
                        stage: str | None = Form(None), observations: str = Form(""), pattern: str | None = Form(None),
                        incidence: float | None = Form(None), scenario: str | None = Form(None),
                        lat: float | None = Form(None), lon: float | None = Form(None),
                        parent_id: int | None = Form(None), source: str = Form("web"), save: bool = Form(True),
                        wx: str | None = Form(None)):
    """One crop-health check: optional leaf photo + plot context -> diagnosis, uncertainty, forecast, next steps."""
    scope, who = scope_of(request), _who(request)
    plot = fieldbook.get_plot(plot_id, scope) if plot_id else None
    if plot_id and not plot:
        raise HTTPException(404, "No such plot")
    if parent_id and not fieldbook.get_report(parent_id, full=False, scope=scope):
        raise HTTPException(404, "No such report")
    owner = plot.get("user") if plot else who["username"] if who and who["role"] == "farmer" else None
    obs = [o for o in observations.split(",") if o in risk.OBSERVATIONS]
    stage = stage or (plot or {}).get("current_stage")
    probs = quality = thumb = sev = stab = None
    if file is not None and file.filename:
        if "leaf_model" not in M:
            raise HTTPException(503, "Leaf model not loaded")
        try:
            img = _open_photo(await file.read())
            img.load()
        except Exception:
            raise HTTPException(400, "Not an image")
        ev = _photo_evidence(img)
        quality, probs, thumb, sev, stab = ev["quality"], ev["probs"], ev["thumb"], ev["sev"], ev["stab"]
    here = lat is not None and lon is not None and -90 <= lat <= 90 and -180 <= lon <= 180
    if plot and plot.get("lat") is not None and plot.get("lon") is not None:
        lat, lon = plot["lat"], plot["lon"]
    elif here:
        lat, lon = round(lat, 2), round(lon, 2)                 # no plot location: the weather where the person stands
    else:
        lat, lon = hub.loc["lat"], hub.loc["lon"]
    hourly, wsrc, now = _hourly_weather(lat, lon, scenario)
    sent = WX_SENT.get(wx) if wx else None
    if sent and not scenario and "Open-Meteo" not in wsrc and time.time() - sent[0] < 3600 \
            and abs(sent[1] - lat) < 0.1 and abs(sent[2] - lon) < 0.1:
        hourly, wsrc, now = sent[3]
    wfeat = risk.weather_features(hourly, now)
    sensor = None
    if (plot is None or plot.get("sensor")) and hub.latest and hub.source == "arduino":   # real readings only
        sensor = {k: hub.latest.get(k) for k in ("air_t", "hum", "soil_pct", "soil_t")}
    nb = fieldbook.neighbour_pressure(lat, lon, exclude_plot=plot_id)
    res = risk.assess(probs, quality, wfeat, stage, obs, pattern, sensor,
                      temperature=risk.load_temperature(), neighbour_pressure=nb, incidence=incidence, stab=stab)
    res.update(weather_source=wsrc, stage=stage, nearby=nb, sensor=sensor,
               plot=dict(id=plot["id"], name=plot["name"], village=plot["village"]) if plot else None)
    if sev:
        res["lesion"] = dict(pct=sev["pct"], level=sev["level"])
    res["progress"] = fieldbook.compare(fieldbook.previous_report(plot_id, parent_id), res, incidence) if plot_id else None
    if res["progress"] and not parent_id:
        parent_id = res["progress"]["before"]["id"]
    if save:
        res["report_id"] = fieldbook.add_report(dict(plot_id=plot_id, parent_id=parent_id, source=source, stage=stage,
                                                     observations=obs, pattern=pattern, incidence=incidence,
                                                     thumb=thumb, result=res, user=owner))
    if sev and sev.get("overlay"):
        res["lesion"]["overlay"] = sev["overlay"]          # picture only in the reply, not stored
    res["advisory"] = {l: i18n.advisory(res, l, plot, progress=res.get("progress")) for l in i18n.LANGS}
    res["lang"] = (plot or {}).get("lang") or "en"
    if save:
        _ph_check(res, source, probs is not None)
    return res


@app.get("/api/health/reports")
def health_reports(request: Request, plot_id: int | None = None, status: str | None = None, n: int = 50):
    return fieldbook.list_reports(plot_id, status, min(max(n, 1), 500), scope_of(request))


@app.get("/api/health/reports/{rid}")
def health_report(request: Request, rid: int):
    r = fieldbook.get_report(rid, scope=scope_of(request))
    if not r:
        raise HTTPException(404, "No such report")
    return r


@app.get("/api/health/reports/{rid}/photo")
def health_report_photo(request: Request, rid: int):
    b = fieldbook.report_thumb(rid, scope_of(request))
    if not b:
        raise HTTPException(404, "No photo")
    return Response(b, media_type="image/jpeg", headers={
        "Cache-Control": "max-age=86400" if fieldbook.report_thumb(rid, fieldbook.PUBLIC) else "private, no-store"})


@app.post("/api/health/reports/{rid}/review", dependencies=[Depends(staff_required)])
def health_review(rid: int, body: dict = Body(...)):
    verdict = body.get("verdict")
    if verdict not in ("confirm", "correct", "reject"):
        raise HTTPException(400, "verdict must be confirm, correct or reject")
    if verdict == "correct" and body.get("label") not in risk.LABELS + risk.ABIOTIC:
        raise HTTPException(400, "Pick the correct problem")
    r = fieldbook.review(rid, verdict, body.get("label"), (body.get("note") or "").strip() or None,
                         (body.get("reviewer") or "").strip() or "Agronomist")
    if not r:
        raise HTTPException(404, "No such report")
    warned = fieldbook.make_warnings(rid) if verdict in ("confirm", "correct") else []
    if warned and hub.notifier:
        try:
            hub.notifier.raise_alert("disease", "critical" if risk.IPM.get(r["final_label"], {}).get("urgency") == "high" else "warning",
                                     f"{r['final_label']} confirmed near {r.get('village') or 'a plot'}",
                                     f"An expert confirmed {r['final_label']}. {len(warned)} plot(s) within 5 km were warned.", force=True)
        except Exception as e:
            print("[health] alert not sent:", e)
    r["warned"] = len(warned)
    full = fieldbook.get_report(rid, full=True)
    if full and full.get("chat_id") and verdict in ("confirm", "correct", "reject"):
        lang = full.get("lang") or "en"
        if verdict == "reject":
            text = {"en": "Update on your leaf photo: the expert found no disease problem. Keep checking your plants weekly.",
                    "kn": "ನಿಮ್ಮ ಎಲೆ ಫೋಟೋ ಬಗ್ಗೆ: ತಜ್ಞರಿಗೆ ಯಾವುದೇ ರೋಗ ಕಂಡುಬಂದಿಲ್ಲ. ಪ್ರತಿ ವಾರ ಗಿಡಗಳನ್ನು ಪರೀಕ್ಷಿಸುತ್ತಿರಿ.",
                    "hi": "आपकी पत्ती की फोटो पर: विशेषज्ञ को कोई रोग नहीं मिला। हर हफ़्ते पौधे जाँचते रहें।"}[lang]
        else:
            text = i18n.advisory(full["result"], lang, None, review=full, progress=full["result"].get("progress"))
        _bot_queue(full["chat_id"], text)
        r["farmer_notified"] = True
    _ph("expert_review_done", dict(verdict=verdict, final_label=r.get("final_label"), plots_warned=len(warned),
                                   farmer_notified=bool(r.get("farmer_notified")),
                                   hours_waited=round((time.time() - datetime.fromisoformat(str(full["ts"])).timestamp()) / 3600, 1)
                                   if full and full.get("ts") else None))
    return r


def _advisory_for(rid: int, lang: str, scope: dict = {}) -> tuple[str, dict]:
    rep = fieldbook.get_report(rid, full=True, scope=scope)
    if not rep:
        raise HTTPException(404, "No such report")
    plot = fieldbook.get_plot(rep["plot_id"]) if rep["plot_id"] else None
    lang = lang if lang in i18n.LANGS else ((plot or {}).get("lang") or "en")
    review = rep if rep["status"] in ("confirmed", "corrected") else None
    return i18n.advisory(rep["result"], lang, plot, review=review, progress=rep["result"].get("progress")), rep


@app.get("/api/health/reports/{rid}/advisory")
def health_advisory(request: Request, rid: int, lang: str = ""):
    text, rep = _advisory_for(rid, lang, scope_of(request))
    return dict(text=text, langs=i18n.LANGS)


@app.post("/api/health/reports/{rid}/send", dependencies=[Depends(staff_required)])
def health_send(rid: int, body: dict = Body(default={})):
    """Send the farmer advisory through the alert channels (Telegram bot / n8n), in the chosen language."""
    text, rep = _advisory_for(rid, body.get("lang", ""))
    if not hub.notifier:
        raise HTTPException(503, "Alerts are not running")
    level = {"red": "critical", "orange": "warning"}.get(rep["alert"], "info")
    title = f"Crop health: {rep['final_label']}" + (f" · {rep['plot_name']}" if rep.get("plot_name") else "")
    hub.notifier.raise_alert("disease", level, title, text, force=True)
    ch = hub.notifier.channel_status()
    subs = len(_bot_state().get("subscribers", []))
    via = [n for n, ok in (("Telegram", ch["telegram"] and ch["telegram_chats"]), ("n8n webhook", ch["n8n"]),
                           (f"Telegram bot via n8n ({subs} subscriber{'s' if subs != 1 else ''})", subs)) if ok]
    return dict(sent=True, via=via, channels=ch)


# ------------------------------------------------------------------ usage analytics (PostHog, optional)
# Off unless a PostHog project token is set: data/posthog.json {"key": "phc_...", "host": "https://us.i.posthog.com"}
# (kept out of git) or the POSTHOG_KEY / POSTHOG_HOST environment variables. Events carry counts and outcomes
# only: no names, phone numbers, chat ids, photos or locations.
ANALYTICS_FILE = ROOT / "data" / "posthog.json"


def _ph_config() -> dict | None:
    cfg = {}
    if ANALYTICS_FILE.exists():
        try:
            cfg = json.loads(ANALYTICS_FILE.read_text())
        except Exception as e:
            print("[analytics] data/posthog.json is not valid JSON:", e)
    key = os.environ.get("POSTHOG_KEY") or cfg.get("key")
    if not key or not str(key).startswith("phc_"):
        return None
    host = (os.environ.get("POSTHOG_HOST") or cfg.get("host") or "https://us.i.posthog.com").rstrip("/")
    return {"key": key, "host": host}


def _ph(event: str, props: dict, who: str = "agrisense-server") -> None:
    """Send one event in the background; never slows or breaks the request."""
    cfg = _ph_config()
    if not cfg:
        return

    def send():
        try:
            import urllib.request
            body = json.dumps({"api_key": cfg["key"], "event": event, "distinct_id": who,
                               "properties": {**props, "$process_person_profile": False, "app": "agrisense"}}).encode()
            req = urllib.request.Request(cfg["host"] + "/i/v0/e/", data=body, headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=5).read()
        except Exception as e:
            print("[analytics] event not sent:", e)
    threading.Thread(target=send, daemon=True).start()


def _ph_check(res: dict, source: str, had_photo: bool) -> None:
    _ph("crop_check_done", dict(source=source, label=res.get("label"), alert=res.get("alert"), confidence=res.get("confidence"),
                                decision=res.get("decision"), stress_type=res.get("stress_type"), had_photo=had_photo,
                                needs_expert=bool(res.get("needs_expert")), lesion_level=(res.get("lesion") or {}).get("level"),
                                progress=(res.get("progress") or {}).get("status")))


@app.get("/api/usage-config")
def analytics_config():
    """The page loads PostHog only when this returns a key (a project token, which is public by design)."""
    cfg = _ph_config()
    return {"key": cfg["key"], "host": cfg["host"]} if cfg else {"key": None}


def _plots_centre(scope: dict = fieldbook.PUBLIC) -> tuple[float, float]:
    """Middle of the plots this person sees; a farmer without plots yet gets the public ones."""
    pts = [(p["lat"], p["lon"]) for p in fieldbook.list_plots(scope) if p.get("lat") is not None]
    if not pts and scope != fieldbook.PUBLIC:
        return _plots_centre()
    if pts:
        return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
    return hub.loc["lat"], hub.loc["lon"]


def _place(request: Request, lat: float | None, lon: float | None) -> tuple[float, float]:
    """Where the weather is wanted: the person's own position if they shared it (to about 1 km), else their plots."""
    if lat is not None and lon is not None and -90 <= lat <= 90 and -180 <= lon <= 180:
        return round(lat, 2), round(lon, 2)
    return _plots_centre(scope_of(request))


def _plan(lat, lon, hourly, src, now) -> dict:
    return dict(source=src, lat=lat, lon=lon, days=risk.daily_outlook(hourly, now), spray=risk.spray_windows(hourly, now),
                **risk.weather_now(hourly, now))


def _outlook(lat, lon, hourly, src, now) -> dict:
    w = risk.weather_features(hourly, now)
    nxt = w.get("next") or w.get("past")
    risks = sorted(({"name": k, "score": v, "why": why.replace(" C", " °C")} for k, (v, why) in risk.weather_risk(nxt).items()),
                   key=lambda r: -r["score"])
    return dict(source=src, forecast=bool(w.get("next")), lat=round(lat, 3), lon=round(lon, 3),
                weather={k: nxt.get(k) for k in ("t_mean", "t_max", "t_min", "rh_mean", "wet_hours_per_day", "rain_mm")} if nxt else None,
                risks=risks[:4])


@app.get("/api/health/plan")
def health_plan(request: Request, lat: float | None = None, lon: float | None = None):
    """Today screen: risk for each of the next 3 days and the best hours to spray."""
    lat, lon = _place(request, lat, lon)
    return _plan(lat, lon, *_hourly_weather(lat, lon))


@app.get("/api/health/outlook")
def health_outlook(request: Request, lat: float | None = None, lon: float | None = None):
    """Today screen: disease and pest risk from the next 3 days of weather, where the plots are."""
    lat, lon = _place(request, lat, lon)
    return _outlook(lat, lon, *_hourly_weather(lat, lon))


@app.post("/api/health/weather")
def health_weather(lat: float = Body(...), lon: float = Body(...), data: dict = Body(...)):
    """The forecast service sometimes refuses this server, because free hosting shares one address between many sites.
    The page then loads the forecast itself and sends it here. It is only used for the sender, never for other visitors."""
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise HTTPException(400, "Not a place")
    try:
        got = _sent_weather(data)
    except (ValueError, TypeError) as e:
        raise HTTPException(400, f"Not a usable forecast: {e}")
    wid = secrets.token_urlsafe(12)
    WX_SENT[wid] = (time.time(), lat, lon, got)
    while len(WX_SENT) > WX_KEEP:
        WX_SENT.pop(next(iter(WX_SENT)), None)
    return dict(id=wid, plan=_plan(lat, lon, *got), outlook=_outlook(lat, lon, *got))


@app.get("/api/health/warnings")
def health_warnings(request: Request, days: int = 14):
    return fieldbook.recent_warnings(days, scope_of(request))


@app.get("/api/health/timeline")
def health_timeline(request: Request, days: int = 21):
    return fieldbook.timeline(min(max(days, 1), 90), scope_of(request))


@app.get("/api/health/labels.csv")
def health_labels_csv(request: Request, synthetic: bool = False):
    rows = fieldbook.labelled(synthetic, scope_of(request))
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["report_id", "ts", "plot", "village", "lat", "lon", "stage", "observations", "pattern", "incidence_pct",
                "model_label", "model_probability", "model_confidence", "expert_status", "expert_label", "reviewer", "expert_note",
                "lesion_pct", "t_mean_3d", "rh_mean_3d", "wet_hours_per_day", "rain_mm_3d", "hutton_days", "has_photo", "synthetic"])
    for r in rows:
        res = json.loads(r["result"] or "{}")
        wp = (res.get("weather") or {}).get("past") or {}
        w.writerow([r["id"], r["ts"], r["plot_name"], r["village"], r["lat"], r["lon"], r["stage"], " ".join(json.loads(r["observations"] or "[]")),
                    r["pattern"], r["incidence"], r["label"], r["probability"], r["confidence"], r["status"], r["expert_label"], r["reviewer"],
                    r["expert_note"], (res.get("lesion") or {}).get("pct"), wp.get("t_mean"), wp.get("rh_mean"), wp.get("wet_hours_per_day"),
                    wp.get("rain_mm"), wp.get("hutton_days"), int(r["thumb"] is not None), r["synthetic"]])
    return Response(out.getvalue(), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=crop_health_labels.csv"})


@app.get("/api/health/labels.zip")
def health_labels_zip(request: Request, synthetic: bool = False):
    """Expert-labelled photos in one folder per class (the layout the leaf-model training script reads) + the CSV."""
    import zipfile
    rows = fieldbook.labelled(synthetic, scope_of(request))
    buf = io.BytesIO()
    n = 0
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("labels.csv", health_labels_csv(request, synthetic).body)
        for r in rows:
            if r["thumb"] and r["status"] in ("confirmed", "corrected") and r["expert_label"] in risk.LABELS:
                z.writestr(f"images/{r['expert_label'].replace(' ', '_')}/report_{r['id']}.jpg", r["thumb"])
                n += 1
        z.writestr("README.txt", f"{n} expert-labelled leaf photos from AgriSense crop-health reports.\n"
                                 "images/<class>/*.jpg can be added to the training set for pipeline/05_train_leaf_yolo.py.\n"
                                 "labels.csv has every reviewed report, including rejected ones and reports without photos.\n")
    return Response(buf.getvalue(), media_type="application/zip", headers={"Content-Disposition": "attachment; filename=crop_health_labels.zip"})


@app.post("/api/health/demo", dependencies=[Depends(admin_required)])
def health_demo(body: dict = Body(default={})):
    """Load (or with {"clear": true} remove) the synthetic Kolar demo plots and reports."""
    from agrisense import demo_field
    if body.get("clear"):
        fieldbook.delete_synthetic()
        return dict(cleared=True)
    if "leaf_model" not in M:
        raise HTTPException(503, "Leaf model not loaded")
    def photo(img):
        buf = io.BytesIO()
        img.convert("RGB").resize((256, 256), Image.BILINEAR).save(buf, "JPEG", quality=82)
        return buf.getvalue()

    def lesion(img):
        m = symptom_map(img, size=128, with_overlay=False)
        return dict(pct=m["pct"], level=m["level"])
    with db.batch():
        return demo_field.seed(_image_probs, photo, int(body.get("per_village", 5)), lesion_fn=lesion)


@app.get("/api/health/map")
def health_map(request: Request, days: int = 14):
    return fieldbook.map_view(days, scope_of(request))


@app.get("/api/health/followups")
def health_followups(request: Request):
    return fieldbook.followups_due(scope=scope_of(request))


@app.get("/api/boot")
def boot(request: Request):
    """What Today, Check and Plots need at start-up, in one answer instead of five."""
    return dict(meta=health_meta(), plots=plots_list(request), map=health_map(request), followups=health_followups(request), warnings=health_warnings(request))


@app.get("/api/boot/weather")
def boot_weather(request: Request):
    return dict(plan=health_plan(request), outlook=health_outlook(request))


@app.get("/api/lan")
def lan_address():
    """The laptop's address on the local Wi-Fi, so a phone can open the dashboard and scan leaves."""
    import socket
    ip = None
    try:
        sck = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sck.connect(("10.255.255.255", 1))      # no packet is sent; this just picks the outgoing interface
        ip = sck.getsockname()[0]
        sck.close()
    except Exception:
        pass
    return dict(ip=ip, port=SERVE.get("port", 8000), open_to_lan=SERVE.get("host") == "0.0.0.0")


# ------------------------------------------------------------ analytics
@app.get("/api/analytics")
def analytics():
    def rd(p):
        return json.loads(p.read_text()) if p.exists() else None
    stream_files = list(STREAM.rglob("*.csv")) if STREAM.exists() else []
    return dict(
        summary=rd(ANALYTICS / "summary.json"), quality=rd(ANALYTICS / "quality_report.json"),
        sources=BIG_DATA_SOURCES,
        models={k: {kk: vv for kk, vv in M.get(k + "_metrics", {}).items() if kk not in ("confusion",)}
                for k in ("crop_model", "yield_model", "leaf_model")},
        stream=dict(files=len(stream_files), mb=round(sum(f.stat().st_size for f in stream_files) / 1e6, 3),
                    rows=hub.stored + stream_rows_before, warehouse_rows=warehouse.count(),
                    warehouse_mb=round(warehouse.DB_PATH.stat().st_size / 1e6, 2) if warehouse.DB_PATH.exists() else 0),
        anomaly=hub.detector.status,
    )


# ------------------------------------------------------------ big data lab
def _bd(fn, *a):
    try:
        return fn(*a)
    except FileNotFoundError:
        raise HTTPException(400, "The data lake is missing. Run: python pipeline/01_ingest_to_lake.py")
    except ValueError as e:
        raise HTTPException(400, str(e))
    except RuntimeError as e:
        raise HTTPException(409, str(e))


@app.get("/api/bigdata/overview")
def bd_overview():
    parts = bigdata.lake_partitions()
    return dict(bigdata.overview(), crops=bigdata.crop_list(), states=[p["state"] for p in parts],
                partitions=parts, health=bigdata.lake_health(), scale=bigdata.scale_stats())


@app.post("/api/bigdata/mapreduce")
def bd_mapreduce(body: dict = Body(...)):
    crop = str(body.get("crop") or "Rice")
    if crop != "All crops" and crop not in bigdata.crop_list(1000):
        raise HTTPException(400, f"unknown crop: {crop}")
    workers = max(1, min(int(body.get("workers") or 2), 8, os.cpu_count() or 1))
    return _bd(bigdata.run_mapreduce, crop, workers)


@app.get("/api/bigdata/prune")
def bd_prune(state: str = "Karnataka", crop: str = "Rice"):
    return _bd(bigdata.prune_demo, state, crop)


@app.post("/api/bigdata/bench")
def bd_bench():
    return _bd(bigdata.format_bench)


@app.post("/api/bigdata/compact", dependencies=[Depends(admin_required)])
def bd_compact():
    return _bd(bigdata.compact_lake)


@app.get("/api/bigdata/scale")
def bd_scale():
    return bigdata.scale_stats()


@app.get("/api/bigdata/sql/schema")
def bd_sql_schema():
    return _bd(bigdata.sql_schema)


@app.post("/api/bigdata/sql")
def bd_sql(body: dict = Body(...)):
    return _bd(bigdata.run_sql, str(body.get("sql") or ""), bool(body.get("explain")))


def main():
    global stream_rows_before
    ap = argparse.ArgumentParser(description="AgriSense live server")
    ap.add_argument("--port", help="serial port, e.g. COM5 or /dev/ttyUSB0 (default: auto-detect)")
    ap.add_argument("--baud", type=int, default=9600)
    ap.add_argument("--sim", action="store_true", help="use the simulator, ignore hardware")
    ap.add_argument("--fallback", action="store_true", help="with --port: fall back to simulator if port fails")
    ap.add_argument("--http", type=int, default=8000, help="web port (default 8000)")
    ap.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to open the dashboard from a phone")
    ap.add_argument("--no-browser", action="store_true", help="don't open the dashboard automatically")
    args = ap.parse_args()
    SERVE.update(host=args.host, port=args.http)

    if STREAM.exists():
        for f in STREAM.rglob("*.csv"):
            with f.open() as fh:
                stream_rows_before += max(0, sum(1 for _ in fh) - 1)
    if not any((LAKE / "crop_production").glob("State_Name=*")):
        # first run after cloning: the Parquet lake is generated, not stored in git
        print("Building the data lake from data/raw (first run, about 20 s) ...")
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "pipeline" / "01_ingest_to_lake.py")], cwd=ROOT, check=False)
    print("Loading models ...")
    load_models()
    warehouse.init()
    print(f"[warehouse] {warehouse.DB_PATH.relative_to(ROOT)}: {warehouse.count():,} readings stored")
    if hub.detector.fit(warehouse.recent(3000)):
        print(f"[anomaly] model trained on {hub.detector.trained_on} past readings")
    else:
        print(f"[anomaly] learning: needs {hub.detector.status['min_train']} readings before it starts scoring")
    hub.notifier = Notifier(status_text=hub.telegram_status,
                            on_alert=lambda a: hub.broadcast({"type": "alert", "alert": a,
                                                              "channels": hub.notifier.channel_status()}))
    ch = hub.notifier.channel_status()
    print(f"[alerts] telegram: {'on, ' + str(ch['telegram_chats']) + ' chat(s)' if ch['telegram'] else 'off'}"
          f" | n8n: {'on, ' + ch['n8n_url'] if ch['n8n'] else 'off'}")
    # Telegram commands (/status, /weather) are answered by the n8n workflow in docs/n8n_agrisense_bot.json,
    # so AgriSense does not poll Telegram itself (two pollers on one bot would steal each other's messages).
    threading.Thread(target=acquisition_loop, args=(args,), daemon=True).start()
    print(f"\n  Dashboard:  http://localhost:{args.http}\n")
    if not args.no_browser:
        import webbrowser
        threading.Timer(2.0, webbrowser.open, args=(f"http://localhost:{args.http}",)).start()
    uvicorn.run(app, host=args.host, port=args.http, log_level="warning")


if __name__ == "__main__":
    main()
