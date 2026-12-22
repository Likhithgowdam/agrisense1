"""Synthetic field reports for demos and evaluation (clearly marked synthetic=1).

Five tomato villages in Kolar district, Karnataka (India's largest tomato belt), each with its own weather
pattern and dominant problem. Reports are produced by running the real engine on PlantVillage sample photos
with scenario weather, so everything on the map comes from the same code path a farmer would use.
"""
from __future__ import annotations

import random
from datetime import date, datetime, timedelta

from PIL import Image

from . import SAMPLES, fieldbook, risk

VILLAGES = [
    # name, lat, lon, weather scenario, dominant problem, its observations, share of plots affected
    ("Mulbagal", 13.165, 78.393, "cool_wet", "Late blight", ["water_soaked", "white_growth"], 0.7),
    ("Srinivaspur", 13.337, 78.212, "warm_humid", "Early blight", ["rings", "older_first", "halo"], 0.5),
    ("Bangarpet", 12.991, 78.178, "hot_dry", "Yellow leaf curl virus", ["whiteflies", "upward_curl"], 0.5),
    ("Malur", 13.004, 77.938, "mild", None, [], 0.0),
    ("Kolar", 13.136, 78.129, "hot_dry", "Spider mites", ["webbing", "speckling"], 0.35),
]
FIELD_NAMES = ["North field", "Tank-side plot", "Well plot", "Hill slope", "Main road plot", "Mango-border plot"]
OWNERS = ["Ramesh", "Lakshmamma", "Venkatesh", "Shivanna", "Manjula", "Narayanappa", "Gowramma", "Srinivas"]


def _sample(label: str, rnd: random.Random) -> Image.Image:
    files = sorted((SAMPLES / "leaves").glob(label.replace(" ", "_") + "_*.jpg"))
    return Image.open(rnd.choice(files)).convert("RGB")


def seed(probs_fn, thumb_fn, n_per_village: int = 5, seed: int = 7, lesion_fn=None) -> dict:
    """probs_fn(img) -> image probabilities in risk.LABELS order; thumb_fn(img) -> JPEG bytes;
    lesion_fn(img) -> {"pct", "level"} damaged-leaf share (optional)."""
    rnd = random.Random(seed)
    fieldbook.delete_synthetic()
    today = date.today()
    T = risk.load_temperature()
    n_plots = n_reports = 0
    for vi, (village, lat, lon, scen, problem, obs, share) in enumerate(VILLAGES):
        for k in range(n_per_village):
            planted = today - timedelta(days=rnd.randint(25, 100))
            pid = fieldbook.add_plot(dict(
                name=FIELD_NAMES[k % len(FIELD_NAMES)], village=village, crop="tomato",
                lat=round(lat + rnd.uniform(-0.018, 0.018), 5), lon=round(lon + rnd.uniform(-0.018, 0.018), 5),
                area_acres=round(rnd.uniform(0.5, 3.0), 1), planted=planted.isoformat(),
                owner=rnd.choice(OWNERS), lang=rnd.choice(["kn", "kn", "en", "hi"]), synthetic=1))
            n_plots += 1
            sick = problem is not None and rnd.random() < share
            visits = rnd.randint(1, 3)
            parent = None
            for v in range(visits):
                days_ago = rnd.randint(1, 4) + (visits - 1 - v) * rnd.randint(3, 5)
                when = datetime.now() - timedelta(days=days_ago, hours=rnd.randint(0, 8))
                if rnd.random() < 0.15 and v == 0 and k == n_per_village - 1:
                    continue                                    # an unvisited plot now and then
                label = problem if sick and (v > 0 or rnd.random() < 0.8) else "Healthy"
                o = rnd.sample(obs, k=min(len(obs), rnd.randint(1, 2))) if label != "Healthy" and rnd.random() < 0.8 else []
                pattern = "patches" if label != "Healthy" else None
                img = _sample(label, rnd) if rnd.random() < 0.85 else None
                stage = fieldbook.stage_from_planted(planted.isoformat(), when.date())
                wfeat = risk.weather_features(risk.scenario_hourly(scen, when), when)
                nb = fieldbook.neighbour_pressure(lat, lon, exclude_plot=pid)
                q = risk.image_quality(img) if img else None
                inc = round(rnd.uniform(5, 35), 1) if label != "Healthy" else 0.0
                res = risk.assess(probs_fn(img) if img else None, q, wfeat, stage, o, pattern, None,
                                  temperature=T, neighbour_pressure=nb, incidence=inc)
                res.update(weather_source="Synthetic: " + risk.SCENARIOS[scen]["label"], stage=stage, nearby=nb,
                           plot=dict(id=pid, name=FIELD_NAMES[k % len(FIELD_NAMES)], village=village), synthetic=True)
                if img is not None and lesion_fn:
                    les = lesion_fn(img)
                    res["lesion"] = dict(pct=les["pct"], level=les["level"])
                if parent:
                    res["progress"] = fieldbook.compare(fieldbook.previous_report(pid, parent), res, inc, now=when)
                rev = {}
                if res["needs_expert"] and days_ago > 2 and rnd.random() < 0.6:
                    right = label if label != "Healthy" else res["label"]
                    if right == res["label"]:
                        rev = dict(status="confirmed", expert_label=right)
                    else:
                        rev = dict(status="corrected", expert_label=right)
                    rev.update(reviewer="Dr. Anitha (KVK Kolar)", reviewed_ts=(when + timedelta(hours=20)).strftime("%Y-%m-%d %H:%M:%S"))
                rid = fieldbook.add_report(dict(
                    ts=when.strftime("%Y-%m-%d %H:%M:%S"), plot_id=pid, parent_id=parent, source="synthetic", stage=stage,
                    observations=o, pattern=pattern, incidence=inc,
                    thumb=thumb_fn(img) if img else None, result=res, synthetic=1,
                    followup_due=(when + timedelta(days=res["followup_days"])).strftime("%Y-%m-%d"), **rev))
                if rev:
                    fieldbook.make_warnings(rid, ts=rev["reviewed_ts"])
                parent = rid
                n_reports += 1
    return dict(plots=n_plots, reports=n_reports)
