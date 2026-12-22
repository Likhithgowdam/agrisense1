"""Field book: plots, crop-health reports, expert reviews and follow-ups.

Stored in MongoDB (Atlas online, a local JSON file offline; see db.py). Ids stay whole numbers.
Collections
  plots     one document per field: location, crop, transplant date (-> growth stage), owner language
  reports   one document per check: photo thumbnail, observations, the engine's assessment, review status
            status: auto (no review needed) | pending (waiting for an expert) | confirmed | corrected | rejected
  warnings  outbreak warnings sent to nearby plots after an expert confirms a disease
Who sees what: plots and reports carry `user`, the farmer account they belong to (none = public). The functions that
answer the website take `scope`, a filter on that field: {} everything (experts), {"user": name} one farmer,
PUBLIC for visitors. Calls without a scope are the server's own and see everything.
An older laptop install kept these in SQLite (data/warehouse/fieldbook.db); setup() copies it over once.
"""
from __future__ import annotations

import json
import math
import sqlite3
from datetime import date, datetime, timedelta

from . import ROOT, db

OLD_SQLITE = ROOT / "data" / "warehouse" / "fieldbook.db"
NO_ID = {"_id": 0}
PUBLIC = {"user": None}        # plots and checks that belong to no account (demo villages, quick checks)
NO_THUMB = {"_id": 0, "thumb": 0}


def _c(name):
    return db.get()[name]


def ensure_indexes(d):
    d["plots"].create_index("id", unique=True)
    d["reports"].create_index("id", unique=True)
    d["reports"].create_index([("plot_id", 1), ("ts", -1)])
    d["reports"].create_index("status")
    d["reports"].create_index("ts")
    d["warnings"].create_index("ts")
    d["warnings"].create_index("report_id")


def import_sqlite(d) -> int:
    """Copy an older SQLite field book into an empty database (laptop upgrade). Returns rows copied."""
    if not OLD_SQLITE.exists() or d["plots"].count_documents({}) or d["reports"].count_documents({}):
        return 0
    con = sqlite3.connect(OLD_SQLITE)
    con.row_factory = sqlite3.Row
    n = 0
    try:
        for table in ("plots", "reports", "warnings"):
            try:
                rows = [dict(r) for r in con.execute(f"SELECT * FROM {table}")]
            except sqlite3.Error:
                continue
            for r in rows:
                if table == "reports":
                    r["has_photo"] = r.get("thumb") is not None
            if rows:
                d[table].insert_many(rows)
                db.bump_counter(table, max(r["id"] for r in rows))
                n += len(rows)
    finally:
        con.close()
    return n


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ------------------------------------------------------------------ growth stage
def stage_from_planted(planted: str | None, on: date | None = None) -> str | None:
    """Tomato stage from days after transplanting (typical Indian hybrid, 110-130 day crop)."""
    if not planted:
        return None
    try:
        d = (on or date.today()) - date.fromisoformat(planted[:10])
    except ValueError:
        return None
    n = d.days
    if n < 0:
        return None
    return "seedling" if n < 21 else "vegetative" if n < 45 else "flowering" if n < 65 else "fruiting" if n < 115 else "maturity"


def _plot(r: dict) -> dict:
    p = dict(r)
    p.pop("_id", None)
    p["auto_stage"] = stage_from_planted(p.get("planted"))
    p["current_stage"] = p.get("stage") or p["auto_stage"]
    return p


# ------------------------------------------------------------------ plots
PLOT_FIELDS = ("name", "village", "crop", "lat", "lon", "area_acres", "planted", "stage", "owner", "lang", "sensor", "synthetic")


def add_plot(p: dict, user: str | None = None) -> int:
    vals = {k: p.get(k) for k in PLOT_FIELDS if k in p}
    vals.setdefault("created", _now())
    vals["created"] = _now()
    full = {k: None for k in PLOT_FIELDS}
    full.update(crop="tomato", lang="en", sensor=0, synthetic=0)
    full.update(vals)
    full["user"] = user
    full["id"] = db.next_id("plots")
    _c("plots").insert_one(full)
    db.saved()
    return full["id"]


def update_plot(pid: int, p: dict):
    vals = {k: p[k] for k in PLOT_FIELDS if k in p}
    if not vals:
        return
    _c("plots").update_one({"id": pid}, {"$set": vals})
    db.saved()


def get_plot(pid: int, scope: dict = {}) -> dict | None:
    r = _c("plots").find_one({"id": pid, **scope}, NO_ID)
    return _plot(r) if r else None


def list_plots(scope: dict = {}) -> list[dict]:
    rows = list(_c("plots").find(dict(scope), NO_ID))
    rows.sort(key=lambda r: (r.get("village") is not None, r.get("village") or "", r.get("name") or ""))
    return [_plot(r) for r in rows]


def delete_synthetic():
    for name in ("warnings", "reports", "plots"):
        _c(name).delete_many({"synthetic": 1})
    db.saved()


# ------------------------------------------------------------------ reports
def add_report(r: dict) -> int:
    res = r.get("result") or {}
    row = dict(
        ts=r.get("ts") or _now(), plot_id=r.get("plot_id"), parent_id=r.get("parent_id"), source=r.get("source", "web"),
        stage=r.get("stage"), observations=json.dumps(r.get("observations") or []), pattern=r.get("pattern"),
        incidence=r.get("incidence"), thumb=r.get("thumb"),
        label=res.get("label"), probability=res.get("probability"), confidence=res.get("confidence"),
        stress_type=res.get("stress_type"), alert=res.get("alert"), needs_expert=int(bool(res.get("needs_expert"))),
        result=json.dumps(res, default=float), status=r.get("status") or ("pending" if res.get("needs_expert") else "auto"),
        followup_due=r.get("followup_due") or (datetime.now() + timedelta(days=res.get("followup_days", 7))).strftime("%Y-%m-%d"),
        synthetic=int(bool(r.get("synthetic"))),
        expert_label=r.get("expert_label"), reviewer=r.get("reviewer"), reviewed_ts=r.get("reviewed_ts"),
        chat_id=r.get("chat_id"), lang=r.get("lang"), expert_note=None, user=r.get("user"),
    )
    row["has_photo"] = row["thumb"] is not None
    row["id"] = db.next_id("reports")
    _c("reports").insert_one(row)
    db.saved()
    return row["id"]


def _join(rows: list[dict], extra=("name", "village")) -> list[dict]:
    """Add plot_name and village (what the SQL LEFT JOIN used to do)."""
    ids = {r.get("plot_id") for r in rows if r.get("plot_id") is not None}
    plots = {p["id"]: p for p in _c("plots").find({"id": {"$in": list(ids)}}, NO_ID)} if ids else {}
    for r in rows:
        p = plots.get(r.get("plot_id")) or {}
        for k in extra:
            r["plot_name" if k == "name" else k] = p.get(k)
    return rows


def _report(r: dict, full: bool = False) -> dict:
    d = dict(r)
    d.pop("_id", None)
    d.pop("thumb", None)
    d["has_photo"] = bool(r.get("has_photo", r.get("thumb") is not None))
    d["observations"] = json.loads(d["observations"] or "[]")
    res = json.loads(d.pop("result") or "{}")
    if full:
        d["result"] = res
    else:
        d["summary"] = dict(alternative=res.get("alternative"), reasons=(res.get("uncertainty") or {}).get("reasons", [])[:3],
                            forecast=(res.get("forecast") or [])[:2], steps=(res.get("next_steps") or [])[:4])
    d["final_label"] = d["expert_label"] if d["status"] in ("confirmed", "corrected") and d["expert_label"] else d["label"]
    return d


def get_report(rid: int, full: bool = True, scope: dict = {}) -> dict | None:
    r = _c("reports").find_one({"id": rid, **scope}, NO_THUMB)
    return _report(_join([r])[0], full) if r else None


def report_thumb(rid: int, scope: dict = {}) -> bytes | None:
    r = _c("reports").find_one({"id": rid, **scope}, {"_id": 0, "thumb": 1})
    return r.get("thumb") if r else None


def list_reports(plot_id: int | None = None, status: str | None = None, limit: int = 50, scope: dict = {}) -> list[dict]:
    q = dict(scope)
    if plot_id:
        q["plot_id"] = plot_id
    if status:
        q["status"] = {"$in": status.split(",")}
    rows = list(_c("reports").find(q, NO_THUMB).sort([("ts", -1), ("id", -1)]).limit(int(limit)))
    return [_report(r) for r in _join(rows)]


def review(rid: int, verdict: str, label: str | None, note: str | None, reviewer: str | None) -> dict | None:
    """Expert decision on a report. confirm = engine was right, correct = right problem is `label`,
    reject = not a real problem / bad report."""
    status = {"confirm": "confirmed", "correct": "corrected", "reject": "rejected"}[verdict]
    r = _c("reports").find_one({"id": rid}, {"_id": 0, "label": 1})
    if not r:
        return None
    final = r.get("label") if verdict == "confirm" else (label if verdict == "correct" else None)
    _c("reports").update_one({"id": rid}, {"$set": dict(status=status, expert_label=final, expert_note=note, reviewer=reviewer, reviewed_ts=_now())})
    db.saved()
    return get_report(rid, full=False)


def followups_due(on: str | None = None, scope: dict = {}) -> list[dict]:
    on = on or date.today().isoformat()
    plots = {p["id"] for p in _c("plots").find(dict(scope), {"_id": 0, "id": 1})}
    rows = list(_c("reports").find({"plot_id": {"$in": list(plots)}}, NO_THUMB))
    latest, parents = {}, {r.get("parent_id") for r in rows if r.get("parent_id")}
    for r in _c("reports").find({}, {"_id": 0, "id": 1, "plot_id": 1, "parent_id": 1}):
        if r.get("parent_id"):
            parents.add(r["parent_id"])
        if r.get("plot_id") is not None:
            latest[r["plot_id"]] = max(latest.get(r["plot_id"], 0), r["id"])
    due = [r for r in rows if r.get("followup_due") and r["followup_due"] <= on and r.get("label") != "Healthy"
           and r.get("status") != "rejected" and r["id"] not in parents and latest.get(r["plot_id"]) == r["id"]]
    due.sort(key=lambda r: r["followup_due"])
    return [_report(r) for r in _join(due)]


# ------------------------------------------------------------------ geography
def km(a_lat, a_lon, b_lat, b_lon) -> float:
    r = 6371.0
    p1, p2 = math.radians(a_lat), math.radians(b_lat)
    dp, dl = p2 - p1, math.radians(b_lon - a_lon)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def _recent_cases(days: int) -> list[dict]:
    since = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
    rows = list(_c("reports").find({"ts": {"$gte": since}, "status": {"$ne": "rejected"}, "plot_id": {"$ne": None}},
                                   {"_id": 0, "thumb": 0, "result": 0}))
    plots = {p["id"] for p in _c("plots").find({}, {"_id": 0, "id": 1})}
    return _join([r for r in rows if r["plot_id"] in plots], extra=("lat", "lon", "village"))


def _case_weight(r) -> float:
    """How much a report counts as evidence of disease nearby: expert-confirmed counts fully."""
    if r["status"] in ("confirmed", "corrected"):
        return 1.0
    return {"high": 0.6, "medium": 0.35}.get(r["confidence"], 0.15)


def neighbour_pressure(lat, lon, exclude_plot: int | None = None, radius_km: float = 5.0, days: int = 14) -> dict:
    """{disease: 0-1} from recent reports on other plots within radius, nearer and confirmed weigh more."""
    if lat is None or lon is None:
        return {}
    acc = {}
    for r in _recent_cases(days):
        if r["plot_id"] == exclude_plot or r["lat"] is None:
            continue
        lab = r["expert_label"] if r["status"] in ("confirmed", "corrected") else r["label"]
        if not lab or lab == "Healthy" or r["stress_type"] == "abiotic":
            continue
        d = km(lat, lon, r["lat"], r["lon"])
        if d > radius_km:
            continue
        acc[lab] = acc.get(lab, 0.0) + _case_weight(r) * (1 - d / radius_km)
    return {k: round(min(1.0, v / 2.0), 3) for k, v in acc.items()}


ALERT_RANK = {"green": 0, "yellow": 1, "orange": 2, "red": 3}


def map_view(days: int = 14, scope: dict = {}) -> dict:
    """Latest status of every plot, village hotspots and a ranked scouting list."""
    plots = list_plots(scope)
    since = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
    latest, counts = {}, {}
    for r in _c("reports").find({}, NO_THUMB):
        k = r.get("plot_id")
        if k not in latest or r["id"] > latest[k]["id"]:
            latest[k] = r
        if r.get("ts", "") >= since:
            counts[k] = counts.get(k, 0) + 1
    villages, out = {}, []
    today = date.today()
    for p in plots:
        r = latest.get(p["id"])
        last = None
        if r:
            res = json.loads(r["result"] or "{}")
            last = dict(id=r["id"], ts=r["ts"], label=r["expert_label"] if r["status"] in ("confirmed", "corrected") and r["expert_label"] else r["label"],
                        confidence=r["confidence"], alert=r["alert"] if r["status"] != "rejected" else "green", status=r["status"],
                        stress_type=r["stress_type"], emerging=res.get("emerging"), top_risk=(res.get("forecast") or [{}])[0].get("name"),
                        followup_due=r["followup_due"])
        age = (today - date.fromisoformat(last["ts"][:10])).days if last else None
        nb = neighbour_pressure(p["lat"], p["lon"], exclude_plot=p["id"])
        # scouting priority: own alert + emerging weather risk + disease nearby + not visited lately
        pr = 0.0
        if last:
            pr += ALERT_RANK.get(last["alert"], 0) * 18 + (last.get("emerging") or 0) * 20
            if last["status"] == "pending":
                pr += 10
            if last["followup_due"] and last["followup_due"] <= today.isoformat() and last["label"] != "Healthy":
                pr += 15
        pr += min(25, sum(nb.values()) * 25)
        pr += 12 if age is None else min(15, age * 1.5)
        why = []
        if last and last["alert"] in ("orange", "red"):
            why.append(f"{last['alert']} alert: {last['label']}")
        if nb:
            k = max(nb, key=nb.get)
            why.append(f"{k} reported nearby")
        if last and (last.get("emerging") or 0) >= 0.5:
            why.append(f"weather favours {last['top_risk']}")
        if age is None:
            why.append("never scouted")
        elif age >= 7:
            why.append(f"last checked {age} days ago")
        if last and last["status"] == "pending":
            why.append("awaiting expert")
        item = dict(**{k: p[k] for k in ("id", "name", "village", "lat", "lon", "crop", "current_stage", "sensor", "area_acres")},
                    user=p.get("user"), owner=p.get("owner"),
                    last=last, reports_recent=counts.get(p["id"], 0), nearby=nb, priority=round(pr), why=why, days_since=age)
        out.append(item)
        v = villages.setdefault(p["village"] or "-", dict(village=p["village"] or "-", plots=0, alerts=0, lat=0.0, lon=0.0, problems={}))
        v["plots"] += 1
        v["lat"] += p["lat"] or 0
        v["lon"] += p["lon"] or 0
        if last and last["alert"] in ("orange", "red") and last["label"] != "Healthy":
            v["alerts"] += 1
            v["problems"][last["label"]] = v["problems"].get(last["label"], 0) + 1
    for v in villages.values():
        v["lat"] = round(v["lat"] / v["plots"], 5)
        v["lon"] = round(v["lon"] / v["plots"], 5)
        v["share"] = round(v["alerts"] / v["plots"], 2)
        v["hotspot"] = v["alerts"] >= 2 and v["share"] >= 0.3
    out.sort(key=lambda x: -x["priority"])
    return dict(plots=out, villages=sorted(villages.values(), key=lambda v: -v["share"]),
                pending=sum(1 for x in out if x["last"] and x["last"]["status"] == "pending"))


# ------------------------------------------------------------------ follow-up progress
def previous_report(plot_id: int | None, parent_id: int | None = None, days: int = 30, chat_id: int | None = None) -> dict | None:
    """The check this one should be compared with: the given parent, else the plot's (or Telegram chat's) latest in `days`."""
    since = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
    if parent_id:
        r = _c("reports").find_one({"id": parent_id}, NO_THUMB)
    elif chat_id and not plot_id:
        r = next(iter(_c("reports").find({"chat_id": chat_id, "ts": {"$gte": since}}, NO_THUMB).sort("id", -1).limit(1)), None)
    elif plot_id:
        r = next(iter(_c("reports").find({"plot_id": plot_id, "ts": {"$gte": since}}, NO_THUMB).sort("id", -1).limit(1)), None)
    else:
        r = None
    if not r:
        return None
    d = dict(r)
    d["result"] = json.loads(d["result"] or "{}")
    return d


def compare(prev: dict | None, res: dict, incidence: float | None, now: datetime | None = None) -> dict | None:
    """Better / worse / same / recovered versus the previous check, with the numbers behind it."""
    if not prev:
        return None
    pres = prev["result"]
    before = dict(label=prev["expert_label"] or prev["label"], alert=prev["alert"], incidence=prev["incidence"],
                  lesion=(pres.get("lesion") or {}).get("pct"), ts=prev["ts"], id=prev["id"])
    after = dict(label=res["label"], alert=res["alert"], incidence=incidence, lesion=(res.get("lesion") or {}).get("pct"))
    score, notes = 0, []
    if before["lesion"] is not None and after["lesion"] is not None:
        dl = after["lesion"] - before["lesion"]
        if abs(dl) >= 3:
            score += 1 if dl > 0 else -1
            notes.append(f"damaged leaf area {before['lesion']:.0f}% → {after['lesion']:.0f}%")
    if before["incidence"] is not None and after["incidence"] is not None:
        di = after["incidence"] - before["incidence"]
        if abs(di) >= 5:
            score += 1 if di > 0 else -1
            notes.append(f"plants affected {before['incidence']:.0f}% → {after['incidence']:.0f}%")
    da = ALERT_RANK.get(after["alert"], 0) - ALERT_RANK.get(before["alert"], 0)
    if da:
        score += 1 if da > 0 else -1
        notes.append(f"alert {before['alert']} → {after['alert']}")
    if before["label"] not in (None, "Healthy") and after["label"] == "Healthy":
        status = "recovered"
    elif score > 0:
        status = "worse"
    elif score < 0:
        status = "better"
    else:
        status = "same"
    days = ((now or datetime.now()) - datetime.fromisoformat(prev["ts"])).days
    return dict(status=status, notes=notes, before=before, after=after, days=days)


# ------------------------------------------------------------------ outbreak warnings
def make_warnings(rid: int, radius_km: float = 5.0, ts: str | None = None) -> list[dict]:
    """After an expert confirms a disease, warn every other plot within radius in its own language."""
    from . import i18n
    from .risk import IPM
    rep = get_report(rid, full=True)
    if not rep or rep["status"] not in ("confirmed", "corrected"):
        return []
    disease = rep["expert_label"]
    if not disease or disease == "Healthy" or disease in ("Water stress", "Heat stress", "Waterlogging", "Nutrient deficiency"):
        return []
    src = get_plot(rep["plot_id"]) if rep["plot_id"] else None
    if not src or src["lat"] is None:
        return []
    out = []
    if _c("warnings").find_one({"report_id": rid}, {"_id": 1}):
        return []                                      # already warned for this case
    for p in list_plots():
        if p["id"] == src["id"] or p["lat"] is None:
            continue
        d = km(src["lat"], src["lon"], p["lat"], p["lon"])
        if d > radius_km:
            continue
        lang = p.get("lang") or "en"
        greet = i18n.t("greet", lang, name=p["owner"]) if p.get("owner") else i18n.t("greet0", lang)
        text = "\n".join([greet, "⚠️ " + i18n.t("outbreak", lang, p=i18n.problem(disease, lang), v=src["village"] or src["name"], km=f"{d:.1f}"),
                          i18n.step(IPM.get(disease, {}).get("scout", ""), lang),
                          "🚫 " + i18n.t("nospray", lang), i18n.t("sign", lang)])
        out.append(dict(ts=ts or _now(), report_id=rid, disease=disease, village=src["village"], plot_id=p["id"], km=round(d, 2),
                        lang=lang, text=text, synthetic=int(bool(rep.get("synthetic")))))
    if out:
        docs = [dict(w, id=db.next_id("warnings")) for w in out]
        _c("warnings").insert_many(docs)
        db.saved()
    return out


def recent_warnings(days: int = 14, scope: dict = {}) -> list[dict]:
    since = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
    rows = list(_c("warnings").find({"ts": {"$gte": since}}, NO_ID))
    rows.sort(key=lambda w: (w.get("km") or 0))
    rows.sort(key=lambda w: w["ts"], reverse=True)
    plots = {p["id"]: p for p in _c("plots").find(dict(scope), NO_ID)}
    if scope:
        rows = [w for w in rows if w.get("plot_id") in plots]
    for w in rows:
        p = plots.get(w.get("plot_id")) or {}
        w.update(plot_name=p.get("name"), plot_village=p.get("village"), owner=p.get("owner"))
    groups = {}
    for r in rows:
        g = groups.setdefault(r["report_id"], dict(report_id=r["report_id"], ts=r["ts"], disease=r["disease"], village=r["village"], plots=[]))
        g["plots"].append(dict(plot_id=r["plot_id"], name=r["plot_name"], village=r["plot_village"], owner=r["owner"], km=r["km"], lang=r["lang"], text=r["text"]))
    return list(groups.values())


# ------------------------------------------------------------------ spread timeline & training data
def timeline(days: int = 21, scope: dict = {}) -> list[dict]:
    since = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
    plots = {p["id"]: p for p in _c("plots").find({"lat": {"$ne": None}, **scope}, NO_ID)}
    rows = []
    for r in _c("reports").find({"ts": {"$gte": since}, "plot_id": {"$in": list(plots)}},
                                {"_id": 0, "id": 1, "ts": 1, "plot_id": 1, "label": 1, "expert_label": 1, "status": 1, "alert": 1, "stress_type": 1}):
        p = plots[r["plot_id"]]
        rows.append(dict(r, lat=p["lat"], lon=p["lon"], village=p.get("village"), name=p.get("name")))
    rows.sort(key=lambda r: r["ts"])
    return [dict(id=r["id"], ts=r["ts"], plot_id=r["plot_id"], lat=r["lat"], lon=r["lon"], village=r["village"], name=r["name"],
                 label=r["expert_label"] if r["status"] in ("confirmed", "corrected") and r["expert_label"] else r["label"],
                 status=r["status"], alert=r["alert"] if r["status"] != "rejected" else "green") for r in rows]


def labelled(include_synthetic: bool = False, scope: dict = {}) -> list[dict]:
    """Expert-reviewed reports: the feedback loop that becomes training and validation data."""
    q = {"status": {"$in": ["confirmed", "corrected", "rejected"]}, **scope}
    if not include_synthetic:
        q["synthetic"] = 0
    rows = list(_c("reports").find(q, NO_ID).sort("id", 1))
    return _join(rows, extra=("name", "village", "lat", "lon"))
