"""STEP 6 - Evaluate the crop-health early-warning engine.

What is measured (results -> models/crop_health_eval.json, docs/evaluation.md, docs/eval/*.png):

  1. Leaf model on the original lab hold-out (the exact 20 % split the model never trained on)
  2. Leaf model on REAL FIELD PHOTOS it has never seen (PlantDoc: phone photos, mixed light, clutter)
  3. Robustness: the lab hold-out made dark / bright / blurred / partly covered / heavily compressed
  4. Calibration: does "80 % sure" mean right 80 % of the time? Temperature scaling fitted on a
     separate calibration split, reported as expected calibration error (ECE) before and after
  5. Photo stability check: re-run each photo flipped / darker / brighter / cropped; does disagreement
     between those views flag wrong answers?
  6. Image-only vs multimodal (photo + weather + crop stage + field notes) on synthetic field reports,
     including stress tests where the weather is uninformative or misleading
  7. Biotic vs abiotic: can it tell disease from water / heat stress when the photo alone cannot?
  8. Lead time: on simulated seasons, how many days before late-blight symptoms does the alert fire,
     and how many alerts are false?

Data (not shipped with the repo; both public):
  PlantVillage  https://github.com/spMohanty/PlantVillage-Dataset   (raw/color/Tomato___*)
  PlantDoc      https://github.com/pratikkayal/PlantDoc-Dataset      (train|test/Tomato*)

Run:  python pipeline/06_evaluate_crop_health.py --plantvillage PATH/raw/color --plantdoc PATH
      (about 6 minutes on a laptop CPU; photo predictions are cached in data/processed/eval_cache.npz)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agrisense import MODELS, PROCESSED, ROOT, datasets, leaf_yolo, risk  # noqa: E402

LABELS = risk.LABELS
L2I = {l: i for i, l in enumerate(LABELS)}
OUT_JSON = MODELS / "crop_health_eval.json"
DOCS = ROOT / "docs"
CHARTS = DOCS / "eval"
CACHE = PROCESSED / "eval_cache.npz"
SEED = 42


# ------------------------------------------------------------------ photos
def square(img):
    w, h = img.size
    s = min(w, h)
    return img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))


def degrade(img, kind, rnd):
    if kind == "dark":
        return ImageEnhance.Brightness(img).enhance(0.45)
    if kind == "bright":
        return ImageEnhance.Brightness(img).enhance(1.7)
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(2.5))
    if kind == "occluded":                       # a finger / another leaf over ~25 % of the frame
        im = img.copy()
        w, h = im.size
        bw, bh = int(w * 0.5), int(h * 0.5)
        x, y = rnd.randint(0, w - bw), rnd.randint(0, h - bh)
        ImageDraw.Draw(im).ellipse((x, y, x + bw, y + bh), fill=(92, 120, 70))
        return im
    if kind == "jpeg":
        import io
        b = io.BytesIO()
        img.save(b, "JPEG", quality=12)
        return Image.open(io.BytesIO(b.getvalue())).convert("RGB")
    return img


def views(img):
    """The stability-check views used in the app (risk.tta_views)."""
    return risk.tta_views(img)


def collect(pv_root: Path, pd_root: Path):
    pv, pdd = datasets.plantvillage(pv_root), datasets.plantdoc(pd_root)
    return pv["lab_holdout"], pv["lab_unseen"], pdd["field_cal"], pdd["field_test"]


def predict_all(model, sets: dict, rnd, tag: str) -> dict:
    """Probabilities for every photo: original, the 5 stability views, and (lab hold-out) degradations."""
    cache = CACHE.with_name(f"eval_cache_{tag}.npz")
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if set(z.files) >= {f"{k}_orig" for k in sets}:
            print("using cached predictions", cache)
            return {k: z[k] for k in z.files}
    out = {}
    t0 = time.time()
    for name, items in sets.items():
        P, V, Q, LES = [], [], [], []
        for k, (p, lab) in enumerate(items):
            try:
                img = square(Image.open(p).convert("RGB"))
            except Exception:
                img = Image.new("RGB", (256, 256), (90, 90, 90))
            P.append(model.predict_proba(img))
            V.append([model.predict_proba(v) for v in views(img)[1:]])
            Q.append(risk.image_quality(img)["score"])
            if name == "lab_holdout":
                for kind in ("dark", "bright", "blur", "occluded", "jpeg"):
                    im2 = degrade(img, kind, rnd)
                    out.setdefault(f"deg_{kind}", []).append(model.predict_proba(im2))
                    out.setdefault(f"degq_{kind}", []).append(risk.image_quality(im2)["usable"])
        out[f"{name}_orig"] = np.array(P)
        out[f"{name}_views"] = np.array(V)
        out[f"{name}_q"] = np.array(Q)
        out[f"{name}_y"] = np.array([L2I[l] for _, l in items])
        print(f"  {name}: {len(items)} photos  ({time.time() - t0:.0f}s)")
    out = {k: np.array(v) for k, v in out.items()}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return out


# ------------------------------------------------------------------ metrics
def calib(p, T):
    z = np.log(np.clip(p, 1e-9, 1)) / T
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def nll(p, y):
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))))


def ece(p, y, bins=10):
    conf, pred = p.max(1), p.argmax(1)
    acc = (pred == y).astype(float)
    e, rows = 0.0, []
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        m = (conf > lo) & (conf <= hi) if b else (conf >= lo) & (conf <= hi)
        if m.sum():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
            rows.append(dict(bin=f"{lo:.1f}-{hi:.1f}", n=int(m.sum()), confidence=round(float(conf[m].mean()), 3), accuracy=round(float(acc[m].mean()), 3)))
    return round(float(e), 4), rows


def fit_temperature(p, y):
    grid = np.exp(np.linspace(np.log(0.5), np.log(20), 200))
    losses = [nll(calib(p, t), y) for t in grid]
    return float(grid[int(np.argmin(losses))])


def cls_report(y, yhat, labels_present=None):
    labs = labels_present or sorted(set(y) | set(yhat))
    pr, rc, f1, n = precision_recall_fscore_support(y, yhat, labels=labs, zero_division=0)
    return [dict(label=LABELS[l], n=int(c), precision=round(float(a), 3), recall=round(float(b), 3), f1=round(float(f), 3))
            for l, a, b, f, c in zip(labs, pr, rc, f1, n)]


def summary(y, yhat, p=None):
    labs = sorted(set(y))
    d = dict(n=int(len(y)), accuracy=round(float((y == yhat).mean()), 4),
             macro_f1=round(float(f1_score(y, yhat, labels=labs, average="macro", zero_division=0)), 4))
    if p is not None:
        d["ece"] = ece(p, y)[0]
    return d


# ------------------------------------------------------------------ synthetic field reports
FAVOURS = {"Late blight": ["cool_wet"], "Early blight": ["warm_humid"], "Septoria leaf spot": ["warm_humid", "cool_wet"],
           "Bacterial spot": ["warm_humid"], "Target Spot": ["warm_humid"], "Leaf Mold": ["warm_humid", "cool_wet"],
           "Spider mites": ["hot_dry"], "Yellow leaf curl virus": ["hot_dry"], "Mosaic virus": list(risk.SCENARIOS),
           "Healthy": list(risk.SCENARIOS)}
STRONG_OBS = {lab: [o for o, (_, lr) in risk.OBSERVATIONS.items() if lr.get(lab, 1) >= 2.0] for lab in LABELS}


def jitter_weather(scen, rnd, now):
    """A scenario with random shifts so no two reports share exactly the same weather."""
    rows = risk.scenario_hourly(scen, now)
    dt, drh, rf = rnd.uniform(-3, 3), rnd.uniform(-8, 8), rnd.uniform(0.3, 1.8)
    return [dict(time=r["time"], t=r["t"] + dt + rnd.gauss(0, 0.8), rh=max(5, min(100, r["rh"] + drh + rnd.gauss(0, 3))), rain=r["rain"] * rf) for r in rows]


def synth_reports(n, photos_p, photos_y, rnd, informative=0.75, obs_rate=0.5, false_obs=0.04, with_obs=True):
    """Field reports with a known answer. `informative` = chance the weather actually favoured the
    true disease (the rest get random weather - a disease can appear in unusual weather)."""
    by_class = {}
    for i, y in enumerate(photos_y):
        by_class.setdefault(int(y), []).append(i)
    classes = sorted(c for c, ix in by_class.items() if len(ix) >= 5)   # too few photos -> one photo reused hundreds of times
    now = datetime(2026, 12, 10, 12)
    out = []
    for _ in range(n):
        c = rnd.choice(classes)
        lab = LABELS[c]
        i = rnd.choice(by_class[c])
        scen = rnd.choice(FAVOURS[lab]) if rnd.random() < informative else rnd.choice(list(risk.SCENARIOS))
        w = risk.weather_features(jitter_weather(scen, rnd, now), now)
        stage = rnd.choice(["vegetative", "flowering", "fruiting", "fruiting", "seedling", "maturity"])
        obs = []
        if with_obs:
            obs = [o for o in STRONG_OBS[lab] if rnd.random() < obs_rate]
            obs += [o for o in risk.OBSERVATIONS if o not in obs and rnd.random() < false_obs]
        out.append(dict(y=c, p=photos_p[i], w=w, stage=stage, obs=obs))
    return out


def run_engine(reports, T, use_image=True, use_context=True):
    """Image-only = the photo alone through the same engine (no weather, stage or notes)."""
    pred, conf, refer, alerts = [], [], [], []
    for r in reports:
        res = risk.assess(r["p"] if use_image else None, None, r["w"] if use_context else None,
                          r["stage"] if use_context else None, r["obs"] if use_context else [], None, None, temperature=T)
        lab = res["label"] if res["label"] in L2I else "Healthy"
        pred.append(L2I[lab])
        conf.append(res["confidence"])
        refer.append(res["needs_expert"])
        alerts.append(res["alert"])
    return np.array(pred), np.array(conf), np.array(refer), np.array(alerts)


# ------------------------------------------------------------------ lead time (simulated seasons)
def season(rnd, days=75):
    """Hourly weather for a season made of weather spells (3-9 days each) with day-to-day noise."""
    start = datetime(2026, 9, 1)
    rows, d = [], 0
    while d < days + 4:
        scen = rnd.choices(list(risk.SCENARIOS), weights=[0.25, 0.3, 0.2, 0.25])[0]
        L = rnd.randint(3, 9)
        sc = risk.SCENARIOS[scen]
        (td, rd, rain), (tn, rn) = sc["day"], sc["night"]
        for dd in range(L):
            dt, drh = rnd.gauss(0, 1.5), rnd.gauss(0, 5)
            for h in range(24):
                t = start + timedelta(days=d + dd, hours=h)
                k = 0.5 - 0.5 * math.cos((h - 4) / 24 * 2 * math.pi)
                rows.append(dict(time=t.strftime("%Y-%m-%dT%H:%M"), t=tn + (td - tn) * k + dt,
                                 rh=max(5, min(100, rn + (rd - rn) * k + drh)), rain=rain * rnd.uniform(0, 2) if h in (15, 16, 17) else 0.0))
        d += L
    return start, rows


def smith_periods(rows):
    """Smith Period (UK late-blight rule, different from the Hutton rule the engine uses):
    two consecutive days with Tmin >= 10 C and >= 11 h of RH >= 90 %."""
    days = {}
    for r in rows:
        days.setdefault(r["time"][:10], []).append(r)
    keys = sorted(days)
    ok = [min(x["t"] for x in days[k]) >= 10 and sum(x["rh"] >= 90 for x in days[k]) >= 11 for k in keys]
    return [keys[i] for i in range(1, len(keys)) if ok[i] and ok[i - 1]]


def lead_time_study(n_plots, rnd, alert_at=0.5):
    leads, missed, alerts_total, false_alerts, outbreaks = [], 0, 0, 0, 0
    for _ in range(n_plots):
        start, rows = season(rnd)
        sp = smith_periods(rows)
        onset = None
        for day in sp:                              # infection on a Smith period (25 %), symptoms 4-7 days later
            if rnd.random() < 0.25:
                onset = datetime.fromisoformat(day) + timedelta(days=rnd.randint(4, 7))
                break
        # engine alert days: next-3-day late-blight risk >= alert_at, forecast with noise (+-1.5 C, +-6 % RH)
        alert_days = []
        for d in range(3, 70):
            now = start + timedelta(days=d, hours=12)
            noisy = [dict(r, t=r["t"] + rnd.gauss(0, 1.5), rh=max(5, min(100, r["rh"] + rnd.gauss(0, 6))))
                     if now < datetime.fromisoformat(r["time"]) <= now + timedelta(days=3) else r
                     for r in rows if now - timedelta(days=3) <= datetime.fromisoformat(r["time"]) <= now + timedelta(days=3)]
            w = risk.weather_features(noisy, now)
            wr = max(risk.weather_risk(w["next"]).get("Late blight", (0,))[0], risk.weather_risk(w["past"]).get("Late blight", (0,))[0])
            if wr >= alert_at:
                alert_days.append(now)
        # count alert EPISODES (consecutive alert days = one alert)
        episodes = []
        for a in alert_days:
            if not episodes or (a - episodes[-1][-1]).days > 1:
                episodes.append([a])
            else:
                episodes[-1].append(a)
        alerts_total += len(episodes)
        if onset and onset <= start + timedelta(days=70):
            outbreaks += 1
            before = [e for e in episodes if e[0] <= onset and (onset - e[0]).days <= 14]
            if before:
                leads.append((onset - before[0][0]).days)
            else:
                missed += 1
        for e in episodes:                           # false: no symptoms within 14 days after the alert started
            if not onset or not (e[0] <= onset <= e[0] + timedelta(days=14)):
                false_alerts += 1
    return dict(plots=n_plots, outbreaks=outbreaks, detected=len(leads), missed=missed,
                detection_rate=round(len(leads) / outbreaks, 3) if outbreaks else None,
                median_lead_days=float(np.median(leads)) if leads else None,
                lead_days_iqr=[float(np.percentile(leads, 25)), float(np.percentile(leads, 75))] if leads else None,
                alert_episodes=alerts_total, false_alert_episodes=false_alerts,
                false_alert_share=round(false_alerts / alerts_total, 3) if alerts_total else None,
                alert_threshold=alert_at)


# ------------------------------------------------------------------ charts
def charts(R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    CHARTS.mkdir(parents=True, exist_ok=True)
    green, grey, blue, red, amber = "#2F7D4A", "#9AA59C", "#2667A0", "#B42318", "#B7791F"
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    # 1. reliability
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.plot([0, 1], [0, 1], ls="--", c=grey, lw=1)
    for key, c, name in (("before", red, "Before (raw model)"), ("after", green, "After temperature scaling")):
        rows = R["calibration"]["field_test"][key + "_bins"]
        ax.plot([r["confidence"] for r in rows], [r["accuracy"] for r in rows], "o-", c=c, label=f"{name}: ECE {R['calibration']['field_test'][key]:.2f}")
    ax.set_xlabel("Stated confidence"), ax.set_ylabel("Actual accuracy"), ax.set_title("Calibration on real field photos")
    ax.legend(frameon=False, fontsize=9), fig.tight_layout(), fig.savefig(CHARTS / "calibration.png", dpi=160), plt.close(fig)
    # 2. lab vs field vs degraded
    rb = R["robustness"]
    names = ["Lab photos", "Dark", "Bright", "Blurred", "Partly covered", "Heavy JPEG", "Real field photos"]
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    x = np.arange(len(names))
    ms = R.get("models", {})
    series = [(k, v) for k, v in ms.items()] or [("current", dict(lab_holdout=R["lab_holdout"], field_test=R["field_test"]["image_only"],
                                                                 robustness={k: v["accuracy"] for k, v in rb.items()}))]
    wd = 0.8 / len(series)
    for n_, (k, m) in enumerate(series):
        vals = [m["lab_holdout"]["accuracy"]] + [m["robustness"][c] for c in ("dark", "bright", "blur", "occluded", "jpeg")] + [m["field_test"]["accuracy"]]
        b = ax.bar(x + (n_ - (len(series) - 1) / 2) * wd, vals, wd, color=grey if k == "lab_only" else green,
                   label="Original (lab only)" if k == "lab_only" else "Retrained (lab + field)")
        ax.bar_label(b, labels=[f"{v * 100:.0f}" for v in vals], fontsize=8)
    ax.set_xticks(x, names), ax.legend(frameon=False, fontsize=9)
    ax.set_ylim(0, 1.08), ax.set_ylabel("Accuracy (photo only)"), ax.set_title("Leaf model: lab vs harder conditions")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right"), fig.tight_layout(), fig.savefig(CHARTS / "robustness.png", dpi=160), plt.close(fig)
    # 3. image-only vs multimodal
    mm = R["multimodal"]
    groups = [("Weather fits\n(75 %)", "informative"), ("Weather random\n(25 % fits)", "uninformative"), ("Photo + weather,\nno field notes", "no_notes")]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(len(groups))
    a = [mm[k]["image_only"]["macro_f1"] for _, k in groups]
    c = [mm[k]["multimodal"]["macro_f1"] for _, k in groups]
    b1 = ax.bar(x - 0.18, a, 0.36, color=blue, label="Photo only")
    b2 = ax.bar(x + 0.18, c, 0.36, color=green, label="Photo + weather + stage + notes")
    ax.bar_label(b1, labels=[f"{v:.2f}" for v in a], fontsize=9), ax.bar_label(b2, labels=[f"{v:.2f}" for v in c], fontsize=9)
    ax.set_xticks(x, [g for g, _ in groups]), ax.set_ylim(0, 1.05), ax.set_ylabel("Macro F1"), ax.set_title("Synthetic field reports with real field photos")
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2), fig.tight_layout(), fig.savefig(CHARTS / "multimodal.png", dpi=160), plt.close(fig)
    # 4. selective prediction
    sp = R["selective"]["field_test"]
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    ax.plot([r["coverage"] for r in sp], [r["accuracy"] for r in sp], "o-", c=green)
    last = None
    for r in sp:                                         # label each point once (rules that give the same result share a point)
        if last and abs(r["coverage"] - last[0]) < 0.03 and abs((r["accuracy"] or 0) - last[1]) < 0.03:
            continue
        ax.annotate(r["rule"].replace("conf", "confidence "), (r["coverage"], r["accuracy"]), textcoords="offset points", xytext=(6, -14), fontsize=8)
        last = (r["coverage"], r["accuracy"] or 0)
    ax.set_xlabel("Share of photos answered without an expert"), ax.set_ylabel("Accuracy on those"), ax.set_xlim(0, 1.05), ax.set_ylim(0, 1.05)
    ax.set_title("Sending unsure cases to an expert"), fig.tight_layout(), fig.savefig(CHARTS / "selective.png", dpi=160), plt.close(fig)


# ------------------------------------------------------------------ main
def photo_metrics(P, T):
    """Photo-only numbers for one model (used to compare the original and the field-trained model)."""
    out = {}
    for k in ("lab_holdout", "field_test"):
        p, y = calib(P[f"{k}_orig"], T), P[f"{k}_y"]
        out[k] = summary(y, p.argmax(1), p) | dict(per_class=cls_report(y, p.argmax(1), sorted(set(y))))
    out["robustness"] = {kind: round(float((calib(P[f"deg_{kind}"], T).argmax(1) == P["lab_holdout_y"]).mean()), 4)
                         for kind in ("dark", "bright", "blur", "occluded", "jpeg")}
    return out


def tune(P, T, rnd_seed=SEED):
    """Pick the weather weight and healthy floor on synthetic reports built from CALIBRATION photos only."""
    best, grid = None, []
    rep = synth_reports(600, P["field_cal_orig"], P["field_cal_y"], random.Random(rnd_seed + 99), informative=0.6)
    y = np.array([r["y"] for r in rep])
    healthy = y == L2I["Healthy"]
    for w in (0.25, 0.5, 0.75, 1.0):
        for floor in (0.3, 0.5, 0.7):
            risk.PRIOR_WEIGHT, risk.HEALTHY_FLOOR = w, floor
            pm, cm_, rm, am = run_engine(rep, T)
            f1 = f1_score(y, pm, labels=sorted(set(y)), average="macro", zero_division=0)
            fa = float(((am == "orange") | (am == "red"))[healthy].mean()) if healthy.any() else 0.0
            score = f1 - 0.5 * fa
            grid.append(dict(prior_weight=w, healthy_floor=floor, macro_f1=round(float(f1), 3), false_alert_rate=round(fa, 3), score=round(score, 3)))
            if best is None or score > best["score"]:
                best = grid[-1]
    risk.PRIOR_WEIGHT, risk.HEALTHY_FLOOR = best["prior_weight"], best["healthy_floor"]
    (MODELS / "crop_health_tuning.json").write_text(json.dumps(dict(prior_weight=best["prior_weight"], healthy_floor=best["healthy_floor"],
                                                                     chosen_by="macro F1 - 0.5 x false-alert rate on calibration-photo reports"), indent=1))
    return dict(best=best, grid=grid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plantvillage", required=True, type=Path, help=".../PlantVillage-Dataset/raw/color")
    ap.add_argument("--plantdoc", required=True, type=Path, help=".../PlantDoc-Dataset")
    ap.add_argument("--reports", type=int, default=1500)
    ap.add_argument("--seasons", type=int, default=200)
    a = ap.parse_args()
    rnd = random.Random(SEED)
    lab, pv_cal, f_cal, f_test = collect(a.plantvillage, a.plantdoc)
    sets = dict(lab_holdout=lab, pv_cal=pv_cal, field_cal=f_cal, field_test=f_test)
    print(f"lab hold-out {len(lab)} · calibration {len(pv_cal)} lab + {len(f_cal)} field · field test {len(f_test)}")
    # models: the app's current model is the one analysed in depth; the lab-only original is compared when present
    models = {}
    lab_only = MODELS / "leaf_yolo_lab.onnx"
    if lab_only.exists():
        models["lab_only"] = (lab_only, MODELS / "leaf_yolo_lab_metrics.json")
    models["current"] = (MODELS / "leaf_yolo.onnx", MODELS / "leaf_yolo_metrics.json")
    Ps = {}
    for tag, (onnx, meta) in models.items():
        print(f"model '{tag}': {onnx.name}")
        Ps[tag] = predict_all(leaf_yolo.load(onnx, meta), sets, random.Random(SEED), tag + "_" + str(int(onnx.stat().st_mtime)))
    P = Ps["current"]
    R = dict(generated=datetime.now().isoformat(timespec="seconds"),
             model=json.loads(models["current"][1].read_text()).get("chosen"),
             data=dict(lab_holdout=len(lab), calibration_lab=len(pv_cal), calibration_field=len(f_cal), field_test=len(f_test),
                       field_classes=sorted({l for _, l in f_test}),
                       sources=dict(lab="PlantVillage tomato (the 20 % split held out from training)",
                                    field="PlantDoc tomato: real photos with clutter and mixed light; the test photos were never used for training")))

    # calibration: T fitted on the calibration split, field and lab photos weighted equally
    def fit_T(Pm):
        k = min(len(Pm["field_cal_y"]), len(Pm["pv_cal_y"]))
        idx = np.random.default_rng(SEED).choice(len(Pm["pv_cal_y"]), k, replace=False)
        return fit_temperature(np.vstack([Pm["pv_cal_orig"][idx], Pm["field_cal_orig"]]), np.concatenate([Pm["pv_cal_y"][idx], Pm["field_cal_y"]]))
    Ts = {tag: fit_T(Pm) for tag, Pm in Ps.items()}
    T = Ts["current"]
    (MODELS / "leaf_calibration.json").write_text(json.dumps(dict(
        temperature=round(T, 3), fitted_on=f"{2 * len(P['field_cal_y'])} calibration photos (half PlantDoc field, half unseen PlantVillage)",
        method="temperature scaling, minimum negative log-likelihood", date=R["generated"]), indent=2))
    print(f"temperature T = {T:.2f}")
    R["calibration"] = dict(temperature=round(T, 3))
    for k in ("lab_holdout", "field_test"):
        p0, y = P[f"{k}_orig"], P[f"{k}_y"]
        e0, b0 = ece(p0, y)
        e1, b1 = ece(calib(p0, T), y)
        R["calibration"][k] = dict(before=e0, after=e1, before_bins=b0, after_bins=b1,
                                   mean_conf_before=round(float(p0.max(1).mean()), 3), mean_conf_after=round(float(calib(p0, T).max(1).mean()), 3),
                                   accuracy=round(float((p0.argmax(1) == y).mean()), 3))

    # model comparison (photo only)
    R["models"] = {tag: dict(file=models[tag][0].name, temperature=round(Ts[tag], 3), **photo_metrics(Pm, Ts[tag])) for tag, Pm in Ps.items()}

    # photo-only detail for the current model
    p, y = calib(P["lab_holdout_orig"], T), P["lab_holdout_y"]
    R["lab_holdout"] = summary(y, p.argmax(1), p) | dict(per_class=cls_report(y, p.argmax(1)))
    p, y = calib(P["field_test_orig"], T), P["field_test_y"]
    R["field_test"] = dict(image_only=summary(y, p.argmax(1), p) | dict(per_class=cls_report(y, p.argmax(1), sorted(set(y)))),
                           confusion=dict(labels=[LABELS[i] for i in range(10)], matrix=confusion_matrix(y, p.argmax(1), labels=list(range(10))).tolist()))
    pv_mean = calib((P["field_test_orig"] + P["field_test_views"].sum(1)) / (1 + P["field_test_views"].shape[1]), T)
    R["field_test"]["image_tta"] = summary(y, pv_mean.argmax(1), pv_mean)

    # robustness
    R["robustness"] = {}
    yl = P["lab_holdout_y"]
    for kind in ("dark", "bright", "blur", "occluded", "jpeg"):
        pk = calib(P[f"deg_{kind}"], T)
        usable = P[f"degq_{kind}"].astype(bool)
        R["robustness"][kind] = dict(accuracy=round(float((pk.argmax(1) == yl).mean()), 4),
                                     flagged_by_photo_check=round(float(1 - usable.mean()), 3),
                                     accuracy_when_passed=round(float((pk.argmax(1) == yl)[usable].mean()), 4) if usable.any() else None)

    # stability check
    def stab(orig, vs):
        return (vs.argmax(2) == orig.argmax(1)[:, None]).mean(1)
    st = {}
    for k in ("lab_holdout", "field_test"):
        s_ = stab(P[f"{k}_orig"], P[f"{k}_views"])
        correct = P[f"{k}_orig"].argmax(1) == P[f"{k}_y"]
        conf = calib(P[f"{k}_orig"], T).max(1)
        st[k] = dict(mean_agreement=round(float(s_.mean()), 3), unstable_share=round(float((s_ < 0.6).mean()), 3),
                     accuracy_stable=round(float(correct[s_ >= 0.6].mean()), 3) if (s_ >= 0.6).any() else None,
                     accuracy_unstable=round(float(correct[s_ < 0.6].mean()), 3) if (s_ < 0.6).any() else None,
                     auroc_confidence=round(float(roc_auc_score(correct, conf)), 3) if 0 < correct.mean() < 1 else None,
                     auroc_conf_x_stability=round(float(roc_auc_score(correct, conf * (0.5 + 0.5 * s_))), 3) if 0 < correct.mean() < 1 else None)
    R["stability"] = st

    # selective prediction
    s_ft = stab(P["field_test_orig"], P["field_test_views"])
    pc = calib(P["field_test_orig"], T)
    corr = pc.argmax(1) == P["field_test_y"]
    sel = []
    for rule, m in (("answer all", np.ones(len(corr), bool)), ("conf>=0.5", pc.max(1) >= 0.5), ("conf>=0.7", pc.max(1) >= 0.7),
                    ("conf>=0.7 & stable", (pc.max(1) >= 0.7) & (s_ft >= 0.6)), ("conf>=0.85 & stable", (pc.max(1) >= 0.85) & (s_ft >= 0.8))):
        sel.append(dict(rule=rule, coverage=round(float(m.mean()), 3), accuracy=round(float(corr[m].mean()), 3) if m.any() else None))
    R["selective"] = dict(field_test=sel)

    # tuning on calibration photos, then multimodal on test photos
    R["tuning"] = tune(P, T)
    print(f"  tuned: weather weight {risk.PRIOR_WEIGHT}, healthy floor {risk.HEALTHY_FLOOR}")
    mm = {}
    for name, kw in (("informative", dict(informative=0.75)), ("uninformative", dict(informative=0.25)),
                     ("no_notes", dict(informative=0.75, with_obs=False))):
        rep = synth_reports(a.reports, P["field_test_orig"], P["field_test_y"], random.Random(SEED + len(name)), **kw)
        y = np.array([r["y"] for r in rep])
        healthy = y == L2I["Healthy"]
        def block(pred, conf, ref, al):
            d = summary(y, pred)
            d["per_class"] = cls_report(y, pred, sorted(set(y)))
            d["false_alert_rate"] = round(float(((al == "orange") | (al == "red"))[healthy].mean()), 3) if healthy.any() else None
            d["false_disease_rate"] = round(float((pred != L2I["Healthy"])[healthy].mean()), 3) if healthy.any() else None
            d["expert_referral_rate"] = round(float(ref.mean()), 3)
            d["accuracy_not_referred"] = round(float((pred == y)[~ref].mean()), 3) if (~ref).any() else None
            d["high_confidence_accuracy"] = round(float((pred == y)[conf == "high"].mean()), 3) if (conf == "high").any() else None
            d["high_confidence_share"] = round(float((conf == "high").mean()), 3)
            return d
        mm[name] = dict(reports=int(len(y)), image_only=block(*run_engine(rep, T, use_context=False)),
                        multimodal=block(*run_engine(rep, T)), settings=kw)
        print(f"  multimodal[{name}]: photo-only F1 {mm[name]['image_only']['macro_f1']:.3f} -> combined {mm[name]['multimodal']['macro_f1']:.3f}")
    R["multimodal"] = mm

    # biotic vs abiotic
    rb = random.Random(SEED + 7)
    healthy_i = [i for i, v in enumerate(P["field_test_y"]) if v == L2I["Healthy"]]
    disease_i = [i for i, v in enumerate(P["field_test_y"]) if v != L2I["Healthy"]]
    now = datetime(2026, 12, 10, 12)
    truth, got = [], []
    for k in range(400):
        kind = rb.choice(["Water stress", "Heat stress", "disease", "disease"])
        if kind == "disease":
            i = rb.choice(disease_i)
            lab_ = LABELS[P["field_test_y"][i]]
            scen = rb.choice(FAVOURS[lab_])
            obs = [o for o in STRONG_OBS[lab_] if rb.random() < 0.5]
            sensor = dict(soil_pct=rb.uniform(45, 75), air_t=rb.uniform(22, 30), hum=rb.uniform(55, 85))
            pattern = rb.choice(["patches", "single", None])
        else:
            i = rb.choice(healthy_i) if rb.random() < 0.6 else rb.choice(disease_i)
            scen = "hot_dry"
            obs = (["wilting"] if rb.random() < 0.8 else []) + (["scorched_edges"] if rb.random() < 0.6 else []) + (["upward_curl"] if rb.random() < 0.3 else [])
            sensor = dict(soil_pct=rb.uniform(5, 22), air_t=rb.uniform(33, 41), hum=rb.uniform(20, 40)) if kind == "Water stress" else \
                dict(soil_pct=rb.uniform(40, 65), air_t=rb.uniform(37, 43), hum=rb.uniform(20, 40))
            pattern = rb.choice(["uniform", "uniform", None])
        w = risk.weather_features(jitter_weather(scen, rb, now), now)
        res = risk.assess(P["field_test_orig"][i], None, w, "fruiting", obs, pattern, sensor, temperature=T)
        truth.append("abiotic" if kind != "disease" else "biotic")
        got.append({"abiotic": "abiotic", "biotic": "biotic", "mixed": "mixed"}.get(res["stress_type"], "unclear"))
    truth, got = np.array(truth), np.array(got)
    R["biotic_abiotic"] = dict(cases=int(len(truth)),
                               abiotic_recognised=round(float((got[truth == "abiotic"] == "abiotic").mean()), 3),
                               abiotic_as_mixed=round(float((got[truth == "abiotic"] == "mixed").mean()), 3),
                               biotic_recognised=round(float((got[truth == "biotic"] == "biotic").mean()), 3),
                               biotic_wrongly_abiotic=round(float((got[truth == "biotic"] == "abiotic").mean()), 3),
                               outcomes={t: {g: int(((truth == t) & (got == g)).sum()) for g in ("biotic", "abiotic", "mixed", "unclear")} for t in ("biotic", "abiotic")})

    # lead time, three alert thresholds on the same simulated seasons
    print("  simulating seasons for lead time ...")
    R["lead_time"] = dict(late_blight={str(th): lead_time_study(a.seasons, random.Random(SEED + 8), th) for th in (0.5, 0.65, 0.8)},
                          note="Outbreaks are generated with the Smith Period rule (25 % chance of infection per Smith period, 4-7 day incubation); "
                               "the engine alerts with the Hutton rule on a noisy 3-day forecast. The two rules differ, so this is not the engine "
                               "checking itself, but it is still a simulation.")
    # the app reads accuracy, per-class recall and the confusion matrix from the model's metrics file
    meta_f = models["current"][1]
    meta = json.loads(meta_f.read_text())
    pl, yl2 = P["lab_holdout_orig"].argmax(1), P["lab_holdout_y"]
    pf, yf = P["field_test_orig"].argmax(1), P["field_test_y"]
    meta.update(holdout_accuracy=round(float((pl == yl2).mean()), 4),
                per_class=[dict(label=r["label"], n=r["n"], recall=r["recall"], precision=r["precision"], f1=r["f1"]) for r in cls_report(yl2, pl, list(range(10)))],
                confusion=confusion_matrix(yl2, pl, labels=list(range(10))).tolist(),
                field_accuracy=round(float((pf == yf).mean()), 4),
                field_per_class=[dict(label=r["label"], n=r["n"], recall=r["recall"], precision=r["precision"], f1=r["f1"]) for r in cls_report(yf, pf, sorted(set(yf)))],
                evaluated=R["generated"])
    meta_f.write_text(json.dumps(meta, indent=1))
    OUT_JSON.write_text(json.dumps(R, indent=1))
    charts(R)
    write_markdown(R)
    print("wrote", OUT_JSON, "and docs/evaluation.md")


def write_markdown(R):
    mm, ft, lb, cal, st = R["multimodal"], R["field_test"], R["lab_holdout"], R["calibration"], R["stability"]
    lts = R["lead_time"]["late_blight"]
    pct = lambda v: "-" if v is None else f"{v * 100:.1f}%"
    L = ["# Crop-health engine: evaluation", "",
         f"_Generated {R['generated']} by `pipeline/06_evaluate_crop_health.py`._", "",
         "## Data", "",
         f"- **Lab hold-out:** {R['data']['lab_holdout']} PlantVillage tomato photos from the 20 % split the leaf model never trained on.",
         f"- **Real field photos:** {R['data']['field_test']} PlantDoc tomato photos (phone and web photos, cluttered backgrounds, mixed light). "
         "None of these test photos was used for training; the retrained model learned from a separate half of PlantDoc. Because both halves come from the same "
         "collection, photos from a new farm or region may score lower than this.",
         f"- **Calibration split:** {R['data']['calibration_lab']} unseen PlantVillage + {R['data']['calibration_field']} PlantDoc photos, kept apart from both test sets.",
         "- **Synthetic field reports:** weather, crop stage and field notes generated around real field-test photos (rules below). No real paired dataset of photo + weather + outcome exists publicly, so this part is a documented simulation.", "",
         "## 0. Leaf model: original vs retrained with field photos", "",
         "| Model | Lab photos | Real field photos | Field macro F1 |", "|---|---|---|---|"] + [
         f"| {dict(lab_only='Original (lab photos only)', current='Retrained (lab + field photos), used by the app').get(k, k)} | {pct(v['lab_holdout']['accuracy'])} | {pct(v['field_test']['accuracy'])} | {v['field_test']['macro_f1']:.3f} |"
         for k, v in R["models"].items()] + ["",
         "## 1. Photo only: lab vs field", "",
         "| Test set | Photos | Accuracy | Macro F1 | ECE |", "|---|---|---|---|---|",
         f"| Lab hold-out (PlantVillage) | {lb['n']} | {pct(lb['accuracy'])} | {lb['macro_f1']:.3f} | {lb['ece']:.3f} |",
         f"| Real field photos (PlantDoc) | {ft['image_only']['n']} | {pct(ft['image_only']['accuracy'])} | {ft['image_only']['macro_f1']:.3f} | {ft['image_only']['ece']:.3f} |",
         f"| Field, with stability-view averaging | {ft['image_tta']['n']} | {pct(ft['image_tta']['accuracy'])} | {ft['image_tta']['macro_f1']:.3f} | {ft['image_tta']['ece']:.3f} |", "",
         "The drop from lab to field is the honest headline: PlantVillage photos are single leaves on a plain background, field photos are not. "
         "This is why the system never acts on the photo alone and sends unsure cases to an expert.", "",
         "### Per class on real field photos (photo only)", "", "| Class | n | Precision | Recall | F1 |", "|---|---|---|---|---|"]
    L += [f"| {r['label']} | {r['n']} | {r['precision']:.2f} | {r['recall']:.2f} | {r['f1']:.2f} |" for r in ft["image_only"]["per_class"]]
    L += ["", "## 2. Robustness on the lab hold-out", "", "| Condition | Accuracy | Flagged by the photo check |", "|---|---|---|",
          f"| Original | {pct(lb['accuracy'])} | - |"]
    names = dict(dark="Dark (45 % brightness)", bright="Over-exposed (170 %)", blur="Blurred (Gaussian 2.5 px)", occluded="Half-covered (finger/leaf)", jpeg="Heavy JPEG (quality 12)")
    L += [f"| {names[k]} | {pct(v['accuracy'])} | {pct(v['flagged_by_photo_check'])} |" for k, v in R["robustness"].items()]
    L += ["", "## 3. Calibration", "",
          f"Temperature scaling with T = {cal['temperature']:.2f}, fitted on the calibration split only.", "",
          "| Test set | ECE before | ECE after | Mean stated confidence before → after | Accuracy |", "|---|---|---|---|---|",
          f"| Lab hold-out | {cal['lab_holdout']['before']:.3f} | {cal['lab_holdout']['after']:.3f} | {pct(cal['lab_holdout']['mean_conf_before'])} → {pct(cal['lab_holdout']['mean_conf_after'])} | {pct(cal['lab_holdout']['accuracy'])} |",
          f"| Field photos | {cal['field_test']['before']:.3f} | {cal['field_test']['after']:.3f} | {pct(cal['field_test']['mean_conf_before'])} → {pct(cal['field_test']['mean_conf_after'])} | {pct(cal['field_test']['accuracy'])} |", "",
          "![calibration](eval/calibration.png)", "",
          "## 4. Photo stability check and sending unsure cases to an expert", "",
          "Each photo is re-checked flipped, darker, brighter and cropped. If fewer than 60 % of those views agree with the original answer, the photo is marked unstable.", "",
          "| Test set | Unstable photos | Accuracy when stable | Accuracy when unstable | AUROC confidence | AUROC confidence × stability |", "|---|---|---|---|---|---|"]
    L += [f"| {'Lab' if k == 'lab_holdout' else 'Field'} | {pct(v['unstable_share'])} | {pct(v['accuracy_stable'])} | {pct(v['accuracy_unstable'])} | {v['auroc_confidence']} | {v['auroc_conf_x_stability']} |" for k, v in st.items()]
    L += ["", "| Rule on field photos | Answered without expert | Accuracy on those |", "|---|---|---|"]
    L += [f"| {r['rule']} | {pct(r['coverage'])} | {pct(r['accuracy'])} |" for r in R["selective"]["field_test"]]
    L += ["", "![selective](eval/selective.png)", "",
          "## 5. Photo only vs photo + weather + crop stage + field notes", "",
          f"{mm['informative']['reports']} synthetic reports per setting, each built around a real **field** photo of known class "
          "(classes with fewer than 5 field test photos, i.e. spider mites, are left out because one photo would be reused hundreds of times). "
          "Weather is drawn from a scenario that favours the true disease (or, in the stress tests, at random); field notes are each strong symptom of the true class ticked with 50 % chance plus 4 % random wrong ticks.", "",
          "| Setting | Method | Accuracy | Macro F1 | Healthy plots wrongly alerted | Sent to expert | Accuracy when not sent |", "|---|---|---|---|---|---|---|"]
    labels = dict(informative="Weather favours the true problem 75 % of the time", uninformative="Weather random (stress test)", no_notes="No field notes")
    for k, v in mm.items():
        for m, name in (("image_only", "Photo only"), ("multimodal", "Combined")):
            b = v[m]
            L.append(f"| {labels[k]} | {name} | {pct(b['accuracy'])} | {b['macro_f1']:.3f} | {pct(b['false_alert_rate'])} | {pct(b['expert_referral_rate'])} | {pct(b['accuracy_not_referred'])} |")
    L += ["", "![multimodal](eval/multimodal.png)", "",
          "### Per class, combined (weather favours the true problem 75 %)", "", "| Class | n | Precision | Recall | F1 | Photo-only F1 |", "|---|---|---|---|---|---|"]
    po = {r["label"]: r for r in mm["informative"]["image_only"]["per_class"]}
    L += [f"| {r['label']} | {r['n']} | {r['precision']:.2f} | {r['recall']:.2f} | {r['f1']:.2f} | {po[r['label']]['f1']:.2f} |" for r in mm["informative"]["multimodal"]["per_class"]]
    ba = R["biotic_abiotic"]
    L += ["", "## 6. Disease or plant stress?", "",
          f"{ba['cases']} synthetic cases (water or heat stress with dry soil / heat readings, wilting or scorch notes, even spread; or a disease with normal readings).", "",
          f"- Water/heat stress recognised as stress: **{pct(ba['abiotic_recognised'])}** (another {pct(ba['abiotic_as_mixed'])} flagged as disease + stress).",
          f"- Diseases kept as disease: **{pct(ba['biotic_recognised'])}**, wrongly called stress: {pct(ba['biotic_wrongly_abiotic'])}.", "",
          "## 7. Lead time for late blight (simulated seasons)", "",
          f"{next(iter(lts.values()))['plots']} simulated 75-day seasons, {next(iter(lts.values()))['outbreaks']} with a late-blight outbreak.", "",
          "| Alert when risk ≥ | Outbreaks warned in the 14 days before symptoms | Median warning | Middle half | Warnings per season | Warnings followed by disease |", "|---|---|---|---|---|---|"]
    for t, v in lts.items():
        L.append(f"| {float(t) * 100:.0f}% | {pct(v['detection_rate'])} | {v['median_lead_days']} days | {v['lead_days_iqr'][0]:.0f}-{v['lead_days_iqr'][1]:.0f} days | "
                 f"{v['alert_episodes'] / v['plots']:.1f} | {pct(1 - v['false_alert_share'])} |")
    L += ["", "A warning means the weather favours infection, not that infection happened: in the simulation only 1 in 4 favourable spells infects the crop, "
          "so most warnings are correctly followed by nothing. What matters is that outbreaks are rarely missed and the warning comes days before symptoms.", "",
          R["lead_time"]["note"], "",
          "## Limitations", "",
          "- The multimodal and lead-time numbers come from simulated reports and seasons built on agronomic rules; they show how the fusion behaves, not field-validated accuracy. The stress tests show the effect when weather does not match.",
          "- PlantDoc has few spider-mite photos and no Target Spot photos, so those classes are not measured on field photos.",
          "- The next step is a small local validation set: expert-confirmed reports from the Expert review screen are exported in exactly the format this script can read (Expert review → Labelled photos).", ""]
    (DOCS / "evaluation.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
