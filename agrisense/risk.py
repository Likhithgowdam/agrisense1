"""Crop-health risk engine: image + weather + crop stage + field observations -> risk, confidence, next step.

Pure functions, no web framework, so every part can be tested and evaluated on its own:

    image_quality(img)           is the photo usable?  (blur, exposure, glare, how much leaf is in frame)
    calibrate(p, T)              temperature-scaled image probabilities (T fitted on held-out photos)
    weather_features(hourly)     leaf-wetness hours, Hutton days, rain, heat, VPD for past and next days
    weather_risk(feat)           0-1 favourability of the weather for each disease / pest
    abiotic_scores(...)          water, heat, waterlogging and nutrient stress from sensors + observations
    assess(...)                  fuses everything into a diagnosis, uncertainty, forecast and IPM next steps

The weather rules are transparent published-style thresholds (Hutton criteria for late blight,
leaf-wetness and temperature windows for the leaf spots, hot-dry spells for mites and whiteflies).
Advice follows integrated pest management: monitor, cultural and mechanical steps first, and chemical
control only after an expert confirms the problem. The engine never prescribes a pesticide or dose.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta

import numpy as np
from PIL import Image, ImageFilter

from . import MODELS

LABELS = ["Bacterial spot", "Early blight", "Healthy", "Late blight", "Leaf Mold", "Mosaic virus",
          "Septoria leaf spot", "Spider mites", "Target Spot", "Yellow leaf curl virus"]
DISEASES = [l for l in LABELS if l != "Healthy"]
PESTS = {"Spider mites"}                                   # the rest are pathogens
ABIOTIC = ["Water stress", "Heat stress", "Waterlogging", "Nutrient deficiency"]

STAGES = ["seedling", "vegetative", "flowering", "fruiting", "maturity"]

# Pairs the image model (and people) confuse, with what to check to tell them apart.
LOOKALIKES = {
    frozenset(["Early blight", "Target Spot"]): "Early blight rings are dark brown with a yellow halo and start on the oldest leaves; Target Spot lesions have a pale centre and also appear on fruit.",
    frozenset(["Bacterial spot", "Septoria leaf spot"]): "Septoria spots have grey centres with tiny black dots (use a hand lens); bacterial spots are dark, greasy and have no dots.",
    frozenset(["Late blight", "Leaf Mold"]): "Turn the leaf over: late blight shows white fuzzy growth at the lesion edge, leaf mould shows olive-green velvet under yellow patches.",
    frozenset(["Bacterial spot", "Early blight"]): "Bacterial spots stay small (under 3 mm) and greasy; early blight spots grow larger with rings.",
    frozenset(["Yellow leaf curl virus", "Mosaic virus"]): "Leaf curl virus curls leaves upward with yellow edges and whiteflies nearby; mosaic shows light/dark green patches.",
    frozenset(["Spider mites", "Healthy"]): "Check the underside with a hand lens for moving dots and fine webbing.",
    frozenset(["Septoria leaf spot", "Target Spot"]): "Septoria spots are many and small (1-3 mm) with black dots; Target Spot lesions are larger with rings.",
}

# ------------------------------------------------------------------ calibration
CAL_FILE = MODELS / "leaf_calibration.json"


def load_temperature() -> float:
    try:
        return float(json.loads(CAL_FILE.read_text())["temperature"])
    except Exception:
        return 1.0


def calibrate(p, T: float = 1.0) -> np.ndarray:
    """Temperature scaling on probabilities: softmax(log p / T). T > 1 softens over-confident output."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-9, 1.0)
    z = np.log(p) / max(T, 1e-3)
    z = np.exp(z - z.max())
    return z / z.sum()


def entropy01(p) -> float:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    return float(-(p * np.log(p)).sum() / math.log(len(p)))


# ------------------------------------------------------------------ image quality
def image_quality(img: Image.Image) -> dict:
    """Checks a photo before trusting the model: sharpness, exposure, glare and leaf coverage.

    Thresholds were set on the PlantVillage samples with synthetic blur / darkening / glare (see eval).
    """
    g = img.convert("L").resize((256, 256), Image.BILINEAR)
    a = np.asarray(g, dtype=np.float32)
    lap = np.asarray(g.filter(ImageFilter.Kernel((3, 3), (0, 1, 0, 1, -4, 1, 0, 1, 0), 1, 128)), dtype=np.float32) - 128
    sharp = float(lap.var())
    bright = float(a.mean())
    contrast = float(a.std())
    glare = float((a >= 250).mean())
    hsv = np.asarray(img.convert("RGB").resize((128, 128)).convert("HSV"), dtype=np.float32) / 255.0
    h, s, v = hsv[..., 0] * 360, hsv[..., 1], hsv[..., 2]
    plant = (s > 0.18) & (v > 0.12) & (h >= 15) & (h <= 170)          # green, yellow and brown tissue
    leaf = float(plant.mean())
    flags = []
    if sharp < 120:
        flags.append(("blur", "Photo is blurry - hold the phone steady and tap to focus on the leaf."))
    if bright < 45:
        flags.append(("dark", "Photo is too dark - move into daylight or shade without deep shadows."))
    elif bright > 215:
        flags.append(("bright", "Photo is overexposed - avoid direct midday sun on the leaf."))
    if glare > 0.08:
        flags.append(("glare", "Strong glare on the leaf - tilt the leaf or shade it."))
    if contrast < 18:
        flags.append(("flat", "Very low contrast - fill the frame with one leaf."))
    if leaf < 0.12:
        flags.append(("no_leaf", "Little or no leaf in the frame - photograph one leaf close up."))
    # 0-1 quality score: each problem costs a share, blur and missing leaf cost most
    penalty = {"blur": 0.55, "no_leaf": 0.5, "dark": 0.3, "bright": 0.3, "glare": 0.2, "flat": 0.2}   # blur alone -> retake (accuracy halves)
    score = max(0.0, 1.0 - sum(penalty[k] for k, _ in flags))
    return dict(score=round(score, 2), usable=score >= 0.5 and not any(k == "no_leaf" for k, _ in flags),
                sharpness=round(sharp, 1), brightness=round(bright, 1), glare_pct=round(glare * 100, 1),
                leaf_pct=round(leaf * 100, 1), flags=[dict(code=k, tip=t) for k, t in flags])


# ------------------------------------------------------------------ photo stability check
def tta_views(img: Image.Image) -> list[Image.Image]:
    """The photo plus four variations a farmer's phone could easily produce: mirrored, darker,
    brighter and a tighter crop. A trustworthy answer should not change between them."""
    from PIL import ImageEnhance, ImageOps
    w, h = img.size
    c = int(min(w, h) * 0.85)
    crop = img.crop(((w - c) // 2, (h - c) // 2, (w - c) // 2 + c, (h - c) // 2 + c)).resize((w, h), Image.BILINEAR)
    return [img, ImageOps.mirror(img), ImageEnhance.Brightness(img).enhance(0.7),
            ImageEnhance.Brightness(img).enhance(1.35), crop]


def stability(view_probs) -> dict:
    """Agreement of the variations with the original answer (view_probs[0] is the original)."""
    vp = np.asarray(view_probs, dtype=np.float64)
    top = int(vp[0].argmax())
    others = vp[1:].argmax(1)
    agree = float((others == top).mean()) if len(others) else 1.0
    changed = sorted({LABELS[int(i)] for i in others if int(i) != top})
    return dict(agreement=round(agree, 2), stable=agree >= 0.6, changed_to=changed, mean=vp.mean(0))


# ------------------------------------------------------------------ weather
def _trap(x, a, b, c, d) -> float:
    if x is None or x <= a or x >= d:
        return 0.0
    if b <= x <= c:
        return 1.0
    return (x - a) / (b - a) if x < b else (d - x) / (d - c)


def _vpd(t, rh):
    es = 0.6108 * math.exp(17.27 * t / (t + 237.3))
    return es * (1 - rh / 100.0)


def _window(rows: list[dict]) -> dict | None:
    """Summarise hourly rows {time, t, rh, rain} into the features the disease rules use."""
    rows = [r for r in rows if r.get("t") is not None and r.get("rh") is not None]
    if len(rows) < 12:
        return None
    days = {}
    for r in rows:
        days.setdefault(str(r["time"])[:10], []).append(r)
    hutton = 0
    for d in days.values():                                # Hutton: Tmin >= 10 C and >= 6 h with RH >= 90 %
        if len(d) >= 12 and min(x["t"] for x in d) >= 10 and sum(x["rh"] >= 90 for x in d) >= 6:
            hutton += 1
    nd = max(1.0, len(rows) / 24)
    wet = [r for r in rows if r["rh"] >= 90 or (r.get("rain") or 0) > 0.2]
    ts = [r["t"] for r in rows]
    day_rows = [r for r in rows if 9 <= int(str(r["time"])[11:13] or 12) <= 17] or rows
    return dict(
        days=round(nd, 1),
        t_mean=round(sum(ts) / len(ts), 1), t_max=round(max(ts), 1), t_min=round(min(ts), 1),
        rh_mean=round(sum(r["rh"] for r in rows) / len(rows), 1),
        wet_hours_per_day=round(len(wet) / nd, 1),
        rh85_hours_per_day=round(sum(r["rh"] >= 85 for r in rows) / nd, 1),
        wet_temp_mean=round(sum(r["t"] for r in wet) / len(wet), 1) if wet else None,
        rain_mm=round(sum((r.get("rain") or 0) for r in rows), 1),
        rain_days=sum(1 for d in days.values() if sum((x.get("rain") or 0) for x in d) >= 1),
        hutton_days=hutton,
        hot_hours_per_day=round(sum(r["t"] >= 35 for r in rows) / nd, 1),
        vpd_day=round(sum(_vpd(r["t"], r["rh"]) for r in day_rows) / len(day_rows), 2),
    )


def weather_features(hourly: list[dict], now: datetime | None = None) -> dict:
    """Split an hourly series into the last 3 days (current pressure) and the next 3 days (forecast)."""
    now = now or datetime.now()
    past, fut = [], []
    for r in hourly:
        t = r["time"] if isinstance(r["time"], datetime) else datetime.fromisoformat(str(r["time"])[:16])
        if now - timedelta(days=3) <= t <= now:
            past.append(r)
        elif now < t <= now + timedelta(days=3):
            fut.append(r)
    return dict(past=_window(past), next=_window(fut))


def weather_risk(w: dict | None) -> dict:
    """0-1 favourability of a 3-day weather window for each disease/pest, with a plain-language reason."""
    out = {}
    if not w:
        return out
    wet = w["wet_hours_per_day"]
    tw = w["wet_temp_mean"] if w["wet_temp_mean"] is not None else w["t_mean"]
    rain = min(1.0, w["rain_mm"] / 10.0)
    dry = max(0.0, 1.0 - wet / 8.0) * (1.0 if w["rain_mm"] < 2 else 0.4)
    # Hutton days, damped when it is too warm for the pathogen (sporangia die above ~27 C)
    lb = max(min(1.0, w["hutton_days"] / 2.0), _trap(tw, 7, 10, 24, 28) * min(1.0, wet / 12.0) * 0.8) * _trap(w["t_mean"], 4, 9, 22, 28)
    out["Late blight"] = (lb, f"{w['hutton_days']} Hutton day(s) (Tmin>=10 C, >=6 h RH>=90%), {wet:.0f} wet h/day")
    out["Early blight"] = (_trap(tw, 13, 20, 30, 35) * min(1.0, wet / 8.0), f"{wet:.0f} leaf-wet h/day at {tw:.0f} C")
    out["Septoria leaf spot"] = (_trap(tw, 12, 18, 26, 31) * min(1.0, wet / 6.0) * (0.6 + 0.4 * rain), f"wet {wet:.0f} h/day, {w['rain_mm']:.0f} mm rain splash")
    out["Bacterial spot"] = (_trap(w["t_mean"], 18, 24, 30, 35) * (0.35 + 0.65 * rain) * min(1.0, 0.3 + wet / 8.0), f"{w['rain_mm']:.0f} mm rain at {w['t_mean']:.0f} C")
    out["Target Spot"] = (_trap(tw, 18, 22, 30, 34) * min(1.0, wet / 10.0), f"{wet:.0f} humid h/day at {tw:.0f} C")
    out["Leaf Mold"] = (_trap(w["t_mean"], 13, 20, 26, 31) * min(1.0, w["rh85_hours_per_day"] / 14.0), f"{w['rh85_hours_per_day']:.0f} h/day above 85% RH")
    out["Spider mites"] = (_trap(w["t_max"], 26, 30, 40, 45) * dry, f"max {w['t_max']:.0f} °C, dry air (VPD {w['vpd_day']} kPa)")
    out["Yellow leaf curl virus"] = (_trap(w["t_mean"], 20, 25, 32, 36) * (0.4 + 0.6 * dry), f"warm dry spell favours whiteflies ({w['t_mean']:.0f} C)")
    out["Mosaic virus"] = (0.25, "spread by hands and tools, not weather")
    return {k: (round(v, 3), why) for k, (v, why) in out.items()}


# crop-stage susceptibility (tomato): multiplier on the weather risk
STAGE_FACTOR = {
    "Late blight":            dict(seedling=1.0, vegetative=1.0, flowering=1.0, fruiting=1.0, maturity=0.8),
    "Early blight":           dict(seedling=0.6, vegetative=0.7, flowering=0.9, fruiting=1.0, maturity=1.0),
    "Septoria leaf spot":     dict(seedling=0.6, vegetative=0.8, flowering=1.0, fruiting=1.0, maturity=0.9),
    "Bacterial spot":         dict(seedling=1.0, vegetative=0.9, flowering=0.9, fruiting=0.9, maturity=0.7),
    "Target Spot":            dict(seedling=0.5, vegetative=0.7, flowering=0.9, fruiting=1.0, maturity=1.0),
    "Leaf Mold":              dict(seedling=0.4, vegetative=0.7, flowering=1.0, fruiting=1.0, maturity=0.9),
    "Spider mites":           dict(seedling=0.6, vegetative=0.8, flowering=1.0, fruiting=1.0, maturity=0.8),
    "Yellow leaf curl virus": dict(seedling=1.0, vegetative=1.0, flowering=0.7, fruiting=0.5, maturity=0.3),
    "Mosaic virus":           dict(seedling=1.0, vegetative=1.0, flowering=0.8, fruiting=0.7, maturity=0.5),
}

# ------------------------------------------------------------------ field observations
# id: (label, {hypothesis: likelihood ratio}); > 1 supports, < 1 argues against.
OBSERVATIONS = {
    "rings":          ("Brown spots with concentric rings", {"Early blight": 3.0, "Target Spot": 2.5}),
    "halo":           ("Yellow halo around spots", {"Early blight": 1.6, "Bacterial spot": 1.8}),
    "water_soaked":   ("Dark, water-soaked or greasy patches", {"Late blight": 2.5, "Bacterial spot": 2.0}),
    "white_growth":   ("White fuzzy growth under the leaf", {"Late blight": 3.0}),
    "olive_velvet":   ("Olive-green velvet under yellow patches", {"Leaf Mold": 3.5}),
    "tiny_spots":     ("Many tiny grey spots with dark edges", {"Septoria leaf spot": 3.0, "Bacterial spot": 1.3}),
    "webbing":        ("Fine webbing or moving dots under leaves", {"Spider mites": 4.0}),
    "speckling":      ("Pale yellow speckling / bronzing", {"Spider mites": 2.5, "Heat stress": 1.3}),
    "whiteflies":     ("Whiteflies on the plants", {"Yellow leaf curl virus": 3.0}),
    "upward_curl":    ("Leaves curling upward", {"Yellow leaf curl virus": 3.0, "Heat stress": 1.5, "Water stress": 1.5}),
    "mottling":       ("Light/dark green mosaic mottling", {"Mosaic virus": 3.5}),
    "older_first":    ("Starts on older, lower leaves", {"Early blight": 1.6, "Septoria leaf spot": 1.6, "Nutrient deficiency": 1.8}),
    "uniform_yellow": ("Even yellowing without spots", {"Nutrient deficiency": 3.0, "Waterlogging": 1.6, "Healthy": 0.5}),
    "wilting":        ("Wilting in the afternoon", {"Water stress": 3.0, "Heat stress": 2.0, "Waterlogging": 1.5}),
    "scorched_edges": ("Dry, scorched leaf edges", {"Heat stress": 2.5, "Water stress": 1.6, "Nutrient deficiency": 1.4}),
}
PATTERNS = {"single": "One or two plants", "patches": "Patches that are spreading", "uniform": "Whole field, evenly"}


def _obs_lr(h: str, obs: list[str]) -> float:
    lr = 1.0
    for o in obs or []:
        if o in OBSERVATIONS:
            lr *= OBSERVATIONS[o][1].get(h, 1.0)
    return lr


# ------------------------------------------------------------------ abiotic stress
def abiotic_scores(sensor: dict | None, w: dict | None, obs: list[str], pattern: str | None,
                   npk: dict | None = None) -> dict:
    """0-1 score for each abiotic stress, with the evidence behind it."""
    s = sensor or {}
    soil, t, rh = s.get("soil_pct"), s.get("air_t"), s.get("hum")
    out = {}
    ev = []
    ws = 0.0
    if soil is not None:
        ws = max(ws, _trap(soil, -1, 0, 15, 35))
        ev.append(f"soil moisture {soil:.0f}%")
    vpd = _vpd(t, rh) if t is not None and rh is not None else (w or {}).get("vpd_day")
    if vpd is not None and vpd > 2.0:
        ws = max(ws, min(1.0, ws + 0.25))
        ev.append(f"VPD {vpd:.1f} kPa")
    out["Water stress"] = [ws, ev]
    hs, ev = 0.0, []
    tmax = max([x for x in (t, (w or {}).get("t_max")) if x is not None], default=None)
    if tmax is not None:
        hs = _trap(tmax, 32, 38, 60, 61)
        ev.append(f"max {tmax:.0f} C")
    out["Heat stress"] = [hs, ev]
    wl, ev = 0.0, []
    if soil is not None:
        wl = _trap(soil, 80, 92, 100, 101)
        ev.append(f"soil moisture {soil:.0f}%")
    if w and w["rain_mm"] > 40:
        wl = max(wl, 0.5)
        ev.append(f"{w['rain_mm']:.0f} mm rain in 3 days")
    out["Waterlogging"] = [wl, ev]
    nd, ev = 0.0, []
    if npk:
        lows = [k for k in ("N", "K") if npk.get(k) is not None and npk.get(k + "_need") is not None and npk[k] < npk[k + "_need"] - 10]
        if lows:
            nd = 0.6
            ev.append("soil test low in " + ", ".join(lows))
    out["Nutrient deficiency"] = [nd, ev]
    # observations and spread pattern update every abiotic score (odds form)
    for k in out:
        p = min(0.97, max(0.03, out[k][0] if out[k][0] > 0 else 0.08))
        odds = p / (1 - p) * _obs_lr(k, obs)
        if pattern == "uniform":
            odds *= 1.8
        elif pattern == "patches":
            odds *= 0.6
        out[k][0] = round(odds / (1 + odds), 3) if (out[k][0] > 0 or _obs_lr(k, obs) > 1) else 0.0
    return {k: dict(score=v[0], evidence=v[1]) for k, v in out.items()}


# ------------------------------------------------------------------ IPM advice (no pesticide doses, ever)
IPM = {
    "Late blight": dict(urgency="high", scout="Check 20 plants across the plot, especially low, shaded and wet corners. Look under leaves at dawn for white growth.",
                        cultural=["Remove and bag infected leaves/plants; do not compost them", "Stop overhead irrigation; water at the base in the morning", "Stake and prune lower leaves for airflow"],
                        escalate="Spreads within days in cool wet weather: get an agronomist/KVK to confirm today before any spray decision."),
    "Early blight": dict(urgency="medium", scout="Inspect the lowest three leaf layers on 20 plants; count plants with ringed spots.",
                         cultural=["Remove spotted lower leaves", "Mulch to stop soil splash", "Keep foliage dry; widen spacing", "Rotate away from tomato/potato next season"],
                         escalate="If more than 10% of plants show spots, ask an agronomist which control is approved locally."),
    "Septoria leaf spot": dict(urgency="medium", scout="Look for many tiny spots with black dots on lower leaves (hand lens).",
                               cultural=["Remove infected lower leaves", "Mulch; avoid working in wet plants", "Clear crop debris after harvest"],
                               escalate="Confirm with an expert before any chemical control."),
    "Bacterial spot": dict(urgency="medium", scout="Check leaves and young fruit for small greasy dark spots after rain.",
                           cultural=["Avoid overhead irrigation and handling wet plants", "Disinfect tools", "Use certified disease-free seed/transplants next time"],
                           escalate="Bacterial diseases need lab or expert confirmation; ask your KVK before treating."),
    "Target Spot": dict(urgency="medium", scout="Check leaves and fruit for lesions with pale centres and rings.",
                        cultural=["Prune for airflow", "Remove infected leaves", "Avoid long leaf wetness (morning irrigation)"],
                        escalate="Confirm with an expert before any chemical control."),
    "Leaf Mold": dict(urgency="low", scout="Turn leaves over: olive-green velvet under yellow patches.",
                      cultural=["Ventilate (open polyhouse sides), keep RH below 85%", "Remove affected leaves", "Space plants wider"],
                      escalate="Usually controlled by ventilation; ask an expert if it keeps spreading."),
    "Spider mites": dict(urgency="medium", scout="Tap leaves over white paper and look for moving dots; check undersides with a hand lens.",
                         cultural=["Spray plants with plain water to knock mites off", "Avoid drought stress; irrigate regularly", "Encourage predatory mites; avoid broad-spectrum sprays that kill them"],
                         escalate="If bronzing spreads, ask an agronomist about approved bio-options such as neem-based products."),
    "Yellow leaf curl virus": dict(urgency="high", scout="Count whiteflies on 20 plants (yellow sticky traps) and mark plants with curled yellow leaves.",
                                   cultural=["Uproot and destroy infected plants early", "Yellow sticky traps for whiteflies", "Remove weed hosts around the field", "Use resistant varieties and insect-net nurseries next season"],
                                   escalate="Viruses have no cure: get an expert to confirm and advise on whitefly management."),
    "Mosaic virus": dict(urgency="high", scout="Mark plants with mottled or distorted leaves; check if they cluster along work rows.",
                         cultural=["Remove infected plants", "Wash hands and disinfect tools between plants", "No smoking/tobacco handling near plants", "Resistant varieties next season"],
                         escalate="Confirm with an expert; there is no chemical cure."),
    "Healthy": dict(urgency="low", scout="Keep weekly scouting: 20 random plants, both leaf sides.",
                    cultural=["Maintain good spacing, drip/basal irrigation and field hygiene"], escalate=""),
    "Water stress": dict(urgency="medium", scout="Check soil moisture at root depth (10-15 cm) in several spots.",
                         cultural=["Irrigate early morning or evening", "Mulch to keep moisture", "Check drip lines for blockages"], escalate=""),
    "Heat stress": dict(urgency="medium", scout="Check for flower drop and sun-scald on fruit.",
                        cultural=["Irrigate in the cool part of the day", "Shade net during peak heat if possible", "Mulch to cool roots"], escalate=""),
    "Waterlogging": dict(urgency="medium", scout="Look for standing water and yellowing/wilting near low spots.",
                         cultural=["Open drainage channels", "Stop irrigation until the topsoil dries", "Raise beds next season"], escalate=""),
    "Nutrient deficiency": dict(urgency="low", scout="Note which leaves yellow first (old leaves: N or K; new leaves: Fe or S).",
                                cultural=["Get a soil test (Soil Health Card) before adding fertiliser", "Add compost/organic matter"],
                                escalate="Ask an agronomist to read the soil test and advise the dose."),
}


def _next_steps(top: str, decision: str, ipm: dict, followup_days: int, alt: str | None) -> list[dict]:
    steps = []
    if decision == "retake":
        steps.append(dict(kind="retake", text="Retake the photo (see tips) before any decision."))
    if alt:
        steps.append(dict(kind="verify", text=LOOKALIKES.get(frozenset([top, alt]), f"Check for signs that separate {top} from {alt}.")))
    if ipm.get("scout"):
        steps.append(dict(kind="scout", text=ipm["scout"]))
    if decision in ("expert", "uncertain") or ipm.get("urgency") == "high":
        steps.append(dict(kind="expert", text=ipm.get("escalate") or "Send to an agronomist for confirmation."))
    for c in ipm.get("cultural", [])[:3]:
        steps.append(dict(kind="ipm", text=c))
    steps.append(dict(kind="monitor", text=f"Re-check the same plants in {followup_days} day{'s' if followup_days > 1 else ''} and upload a new photo."))
    return steps


# ------------------------------------------------------------------ fusion
# How much the weather/stage prior counts next to the photo (exponent), and the lowest prior a healthy
# plant gets in disease weather. Tuned on the calibration split (pipeline/06), never on the test split.
PRIOR_WEIGHT = 0.5
HEALTHY_FLOOR = 0.3


def assess(image_p=None, quality: dict | None = None, wfeat: dict | None = None, stage: str | None = None,
           obs: list[str] | None = None, pattern: str | None = None, sensor: dict | None = None,
           npk: dict | None = None, temperature: float = 1.0, neighbour_pressure: dict | None = None,
           incidence: float | None = None, stab: dict | None = None) -> dict:
    """Combine image, weather, crop stage and observations into one decision with stated uncertainty.

    image_p: model probabilities in LABELS order (or None if no photo).
    neighbour_pressure: {disease: 0-1} from confirmed reports on nearby plots (added on the map).
    """
    obs = obs or []
    weather_conflict = False
    stage = stage if stage in STAGES else None
    past = (wfeat or {}).get("past")
    nxt = (wfeat or {}).get("next")
    wr_now, wr_next = weather_risk(past), weather_risk(nxt)
    reasons = []                                         # why we are (un)sure, in plain language

    # 1. image evidence
    img = None
    if image_p is not None:
        pc = calibrate(image_p, temperature)
        img = dict(zip(LABELS, pc))
    q_ok = quality is None or quality.get("usable", True)
    if quality and quality["flags"]:
        reasons += [f["tip"] for f in quality["flags"]]

    # 2. prior from weather (+ stage + nearby confirmed cases): how plausible is each disease right now
    prior = {}
    for d in DISEASES:
        w = wr_now.get(d, (None,))[0]
        base = 0.2 + 0.8 * w if w is not None else 0.5
        sf = STAGE_FACTOR.get(d, {}).get(stage, 1.0) if stage else 1.0
        nb = 1.0 + 1.5 * (neighbour_pressure or {}).get(d, 0.0)
        prior[d] = base * sf * nb
    prior["Healthy"] = max(HEALTHY_FLOOR, 1.0 - 0.5 * max([wr_now.get(d, (0,))[0] for d in DISEASES] or [0]))

    # 3. fuse: posterior ~ image^a * prior^b * observation likelihood ratios
    a = 1.0 if q_ok else 0.35                          # a poor photo counts for less
    b = PRIOR_WEIGHT if img else 1.0
    post = {}
    for h in LABELS:
        pi = img[h] if img else 1.0 / len(LABELS)
        post[h] = (max(pi, 1e-6) ** a) * (prior[h] ** b) * _obs_lr(h, obs)
    z = sum(post.values())
    post = {h: v / z for h, v in post.items()}
    ranked = sorted(post.items(), key=lambda kv: -kv[1])
    top, ptop = ranked[0]
    second, p2 = ranked[1]
    margin = ptop - p2
    ent = entropy01([v for _, v in ranked])

    # 4. abiotic stress and the biotic/abiotic call
    abio = abiotic_scores(sensor, past, obs, pattern, npk)
    abio_top = max(abio.items(), key=lambda kv: kv[1]["score"])
    # A stress is a diagnosis only when something points to THAT stress: a symptom that fits it, a soil
    # reading (water stress / waterlogging) or even spread across the field. Hot or dry weather alone is a risk.
    soil_ok = sensor is not None and sensor.get("soil_pct") is not None
    supported = {k for k in ABIOTIC if _obs_lr(k, obs) > 1}
    if soil_ok:
        supported |= {"Water stress", "Waterlogging"}
    if pattern == "uniform":
        supported |= set(ABIOTIC)
    diag = [(k, v) for k, v in abio.items() if k in supported and v["score"] > 0]
    symptoms = soil_measured = bool(diag)
    if diag:
        abio_top = max(diag, key=lambda kv: kv[1]["score"])
    # biotic strength = evidence for one specific disease or pest. "Not healthy" alone is not enough:
    # on field photos the model rarely says healthy, which would hide every water or heat problem.
    biotic = max(v for h, v in post.items() if h != "Healthy")
    abiotic = abio_top[1]["score"] if (symptoms or soil_measured) else 0.0
    if pattern == "uniform":
        reasons.append("Even symptoms across the whole field point more to weather, water or nutrients than to a disease.")
    if biotic >= 0.6 and abiotic >= 0.6:
        stress = "mixed"
    elif abiotic >= 0.6 and (biotic < 0.6 or ptop < 0.5):
        stress = "abiotic"
    elif biotic >= 0.6:
        stress = "biotic"
    elif ptop >= 0.6 and top == "Healthy":
        stress = "none"
    else:
        stress = "uncertain"

    # 5. confidence and decision
    lookalike = bool(frozenset([top, second]) in LOOKALIKES and margin < 0.35)
    if lookalike:
        reasons.append(f"{top} and {second} look alike in photos.")
    if img is not None:
        img_top = max(img, key=img.get)
        if img_top != top:
            reasons.append(f"The photo alone suggests {img_top}, but weather and field observations favour {top}.")
        w_top = wr_now.get(top, (None,))[0]
        weather_conflict = top != "Healthy" and w_top is not None and w_top < 0.15 and top not in ("Mosaic virus",)
        if weather_conflict:
            reasons.append(f"Recent weather does not favour {top}; check carefully before acting.")
    else:
        reasons.append("No photo: this is a weather and observation-based risk only.")
    if past is None:
        reasons.append("No weather history available: risk uses the photo and observations only.")

    unstable = stab is not None and not stab["stable"] and q_ok
    if unstable:
        alt_names = " or ".join(stab["changed_to"][:2])
        reasons.append(f"The answer changes when the photo is flipped, darkened or brightened ({alt_names}): take a second photo in even daylight.")
    if not q_ok:
        decision, conf = "retake", "low"
    elif ptop >= 0.75 and margin >= 0.4 and not lookalike and not weather_conflict:
        conf = "high"
        decision = "act" if top == "Healthy" or IPM.get(top, {}).get("urgency") != "high" else "expert"
    elif ptop >= 0.5 and margin >= 0.2:
        conf, decision = "medium", "expert" if top != "Healthy" else "monitor"
    else:
        conf, decision = "low", "uncertain"
    if unstable and conf == "high":                    # an answer that flips with the lighting is never "high"
        conf = "medium"
        decision = "expert" if top != "Healthy" else "monitor"
    prob = ptop
    if stress == "abiotic" and decision != "retake":
        label, prob = abio_top[0], abiotic
        conf = "high" if abiotic >= 0.85 else "medium" if abiotic >= 0.6 else "low"
        decision = "act" if conf == "high" else "monitor"
    else:
        label = top
    ipm = IPM.get(label, {})
    followup = 2 if ipm.get("urgency") == "high" else 4 if conf != "high" else 7
    alt = second if (conf != "high" and second != label) else None

    # 6. forecast: risk for the next 3 days (weather x stage x nearby pressure)
    forecast = []
    for d in DISEASES:
        wn = wr_next.get(d)
        wc = wr_now.get(d)
        if wn is None and wc is None:
            continue
        sf = STAGE_FACTOR.get(d, {}).get(stage, 1.0) if stage else 1.0
        nb = (neighbour_pressure or {}).get(d, 0.0)
        r_next = min(1.0, (wn[0] if wn else wc[0]) * sf + 0.3 * nb)
        r_now = min(1.0, (wc[0] if wc else 0) * sf + 0.3 * nb)
        forecast.append(dict(name=d, pest=d in PESTS, now=round(r_now, 2), next=round(r_next, 2),
                             trend="rising" if r_next - r_now > 0.1 else "falling" if r_now - r_next > 0.1 else "steady",
                             why=(wn or wc)[1]))
    forecast.sort(key=lambda r: -r["next"])

    # overall plot alert: current problem + emerging risk
    cur = 0.0 if label == "Healthy" else prob
    emerging = forecast[0]["next"] if forecast else 0.0
    top_risk = forecast[0]["name"] if forecast else None
    stress_risk = abio_top[1]["score"] * 0.8 if not abiotic else 0.0     # weather-only stress counts as a coming risk
    if stress_risk > emerging:
        emerging = stress_risk
        forecast.insert(0, dict(name=abio_top[0], pest=False, now=round(abio_top[1]["score"], 2), next=round(abio_top[1]["score"], 2),
                                trend="steady", why="; ".join(abio_top[1]["evidence"]) or "weather"))
    # alert level: a problem seen now outranks a risk that is only forecast
    nb_top = (neighbour_pressure or {}).get(top_risk, 0.0) if top_risk else 0.0
    if label != "Healthy" and cur >= 0.5 and conf != "low" and decision != "retake":
        serious = ipm.get("urgency") == "high" or (incidence or 0) >= 20 or (top_risk == label and emerging >= 0.75)
        alert = "red" if serious else "orange"
    elif label != "Healthy" and decision != "retake":
        # unsure suspicion: check it (yellow); orange only if the same problem is confirmed nearby in favourable weather
        alert = "orange" if emerging >= 0.75 and (neighbour_pressure or {}).get(label, 0) >= 0.3 else "yellow"
    elif emerging >= 0.75 and nb_top >= 0.3:
        alert = "orange"                                  # disease next door and weather that favours it
    elif emerging >= 0.5:
        alert = "yellow"
    else:
        alert = "green"
    severity = max(cur * (1.0 if conf != "low" else 0.7), emerging * 0.85)

    return _plain(dict(
        label=label, probability=round(float(prob), 3), confidence=conf, decision=decision, stress_type=stress,
        alternative=dict(label=second, probability=round(float(p2), 3)) if alt else None,
        uncertainty=dict(margin=round(float(margin), 3), entropy=round(ent, 3), lookalike=lookalike, reasons=reasons),
        ranked=[dict(label=h, p=round(float(v), 3), image=round(float(img[h]), 3) if img else None,
                     weather=wr_now.get(h, (None,))[0]) for h, v in ranked[:5]],
        abiotic=[dict(name=k, **v) for k, v in sorted(abio.items(), key=lambda kv: -kv[1]["score"])],
        weather=dict(past=past, next=nxt), forecast=forecast[:5],
        alert=alert, alert_score=round(float(severity), 2),
        current=round(float(cur), 2), emerging=round(float(emerging), 2),
        next_steps=_next_steps(label, decision, ipm, followup, alt["label"] if isinstance(alt, dict) else alt),
        followup_days=followup, incidence=incidence,
        needs_expert=decision in ("expert", "uncertain") or ipm.get("urgency") == "high",
        quality=quality,
        stability=dict(agreement=stab["agreement"], stable=stab["stable"], changed_to=stab["changed_to"]) if stab else None,
    ))


def _plain(o):
    """numpy numbers/bools -> plain Python, so every result can be sent as JSON."""
    if isinstance(o, dict):
        return {k: _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


# ------------------------------------------------------------------ weather sources
def hourly_from_open_meteo(js: dict) -> list[dict]:
    h = js.get("hourly", {})
    n = len(h.get("time", []))
    wind = h.get("wind_speed_10m") or [None] * n          # km/h; missing in older saved copies
    return [dict(time=t, t=tt, rh=rh, rain=pr, wind=wd) for t, tt, rh, pr, wd in
            zip(h.get("time", []), h.get("temperature_2m", []), h.get("relative_humidity_2m", []), h.get("precipitation", []), wind)]


def _as_dt(t) -> datetime:
    return t if isinstance(t, datetime) else datetime.fromisoformat(str(t)[:16])


def daily_outlook(hourly: list[dict], now: datetime | None = None, days: int = 3) -> list[dict]:
    """Disease risk day by day for the next few days (one 24 h window per calendar day)."""
    now = now or datetime.now()
    by_day: dict[str, list[dict]] = {}
    for r in hourly:
        t = _as_dt(r["time"])
        if t.date() >= now.date() and t.date() <= (now + timedelta(days=days - 1)).date():
            by_day.setdefault(t.date().isoformat(), []).append(r)
    out = []
    for d, rows in sorted(by_day.items()):
        w = _window(rows)
        if not w:
            continue
        rk = sorted(((k, v) for k, (v, _) in weather_risk(w).items() if k != "Mosaic virus"), key=lambda x: -x[1])
        top, score = rk[0] if rk else ("", 0.0)
        out.append(dict(date=d, level="high" if score >= .6 else "medium" if score >= .3 else "low",
                        top=top if score >= .3 else None, score=round(score, 2),
                        also=[k for k, v in rk[1:3] if v >= .3],
                        t_min=w["t_min"], t_max=w["t_max"], rain_mm=w["rain_mm"], wet_hours=w["wet_hours_per_day"]))
    return out


def weather_now(hourly: list[dict], now: datetime | None = None, hours: int = 12) -> dict:
    """The forecast hour closest to now, and the next few hours, for the Today weather card."""
    now = now or datetime.now()
    rows = sorted(((_as_dt(r["time"]), r) for r in hourly if r.get("t") is not None), key=lambda x: x[0])
    if not rows:
        return dict(now=None, hours=[])
    cur = min(rows, key=lambda x: abs((x[0] - now).total_seconds()))
    if abs((cur[0] - now).total_seconds()) > 3 * 3600:
        return dict(now=None, hours=[])
    nxt = [(t, r) for t, r in rows if cur[0] <= t <= cur[0] + timedelta(hours=hours)]
    rain24 = sum((r.get("rain") or 0) for t, r in rows if cur[0] <= t < cur[0] + timedelta(hours=24))
    r = cur[1]
    return dict(now=dict(time=cur[0].isoformat(timespec="minutes"), t=round(r["t"], 1), rh=round(r["rh"]) if r.get("rh") is not None else None,
                         wind=round(r["wind"], 1) if r.get("wind") is not None else None, rain=round(r.get("rain") or 0, 1),
                         rain_24h=round(rain24, 1)),
                hours=[dict(time=t.isoformat(timespec="minutes"), t=round(x["t"], 1), rain=round(x.get("rain") or 0, 1)) for t, x in nxt])


SPRAY_RULES = dict(rain_free_h=6, wind_max=15.0, t_min=10.0, t_max=30.0, rh_max=90.0, start=6, end=18)


def spray_windows(hourly: list[dict], now: datetime | None = None, hours: int = 72) -> dict:
    """Daylight hours in the next 3 days that suit spraying: no rain now or in the next 6 h (wash-off),
    light wind (drift), 10-30 C (evaporation and leaf burn) and leaves not soaking wet. Consecutive good
    hours are joined into windows; the best three are returned, earliest first."""
    now = now or datetime.now()
    R = SPRAY_RULES
    rows = sorted(((_as_dt(r["time"]), r) for r in hourly), key=lambda x: x[0])
    fut = [(t, r) for t, r in rows if now <= t + timedelta(minutes=59) and t <= now + timedelta(hours=hours)]
    has_wind = any(r.get("wind") is not None for _, r in fut)
    rain_at = {t: (r.get("rain") or 0) for t, r in rows}

    def why_not(t, r):
        if not (R["start"] <= t.hour < R["end"]):
            return "night"
        if r.get("t") is None or r.get("rh") is None:
            return "no data"
        if any(rain_at.get(t + timedelta(hours=k), 0) > 0.2 for k in range(R["rain_free_h"] + 1)):
            return "rain"
        if has_wind and (r.get("wind") or 0) > R["wind_max"]:
            return "wind"
        if r["t"] > R["t_max"]:
            return "heat"
        if r["t"] < R["t_min"]:
            return "cold"
        if r["rh"] >= R["rh_max"]:
            return "wet leaves"
        return None

    wins, cur, blocked = [], None, {}
    for t, r in fut:
        reason = why_not(t, r)
        if reason is None:
            if cur and t - cur["end"] <= timedelta(hours=1):
                cur["end"] = t; cur["rows"].append(r)
            else:
                cur = dict(start=t, end=t, rows=[r]); wins.append(cur)
        elif reason != "night":
            blocked[reason] = blocked.get(reason, 0) + 1
    good = []
    for w in wins:
        n = len(w["rows"])
        if n < 2:
            continue
        ws = [x["wind"] for x in w["rows"] if x.get("wind") is not None]
        good.append(dict(start=w["start"].isoformat(timespec="minutes"),
                         end=(w["end"] + timedelta(hours=1)).isoformat(timespec="minutes"), hours=n,
                         t_max=round(max(x["t"] for x in w["rows"]), 1),
                         wind_max=round(max(ws), 1) if ws else None,
                         score=n * (1.0 - (max(ws) / 30 if ws else 0.2))))
    best = sorted(sorted(good, key=lambda g: -g["score"])[:3], key=lambda g: g["start"])
    for g in best:
        g.pop("score")
    return dict(windows=best, wind_checked=has_wind, blocked=dict(sorted(blocked.items(), key=lambda x: -x[1])),
                rules=R)


def hourly_from_sensor(rows: list[dict]) -> list[dict]:
    """Hourly means from the sensor stream (used when the internet weather is unavailable)."""
    buckets = {}
    for r in rows:
        if r.get("air_t") is None or r.get("hum") is None:
            continue
        k = str(r["ts"])[:13]
        buckets.setdefault(k, []).append(r)
    out = []
    for k, rs in sorted(buckets.items()):
        out.append(dict(time=k + ":00", t=sum(r["air_t"] for r in rs) / len(rs), rh=sum(r["hum"] for r in rs) / len(rs), rain=0.0))
    return out


# Demo / test weather: 3 days back and 3 days ahead, so the app can be shown without internet.
SCENARIOS = {
    "cool_wet":   dict(label="Cool and wet (late-blight weather)", day=(21, 84, 3.0), night=(14, 97), shift=(-1, +3, 0.8)),
    "warm_humid": dict(label="Warm and humid (leaf-spot weather)", day=(28, 80, 1.5), night=(22, 95), shift=(0, 0, 1.2)),
    "hot_dry":    dict(label="Hot and dry (mites and whiteflies)", day=(37, 32, 0.0), night=(25, 52), shift=(+1, -5, 0)),
    "mild":       dict(label="Mild and dry (low disease pressure)", day=(27, 55, 0.0), night=(18, 72), shift=(0, 0, 0)),
}


def scenario_hourly(name: str, now: datetime | None = None) -> list[dict]:
    """Hourly series for a named scenario; the forecast half drifts by `shift` (dT, dRH, rain factor)."""
    sc = SCENARIOS.get(name) or SCENARIOS["mild"]
    now = (now or datetime.now()).replace(minute=0, second=0, microsecond=0)
    (td, rd, rain), (tn, rn) = sc["day"], sc["night"]
    dt, drh, rf = sc["shift"]
    out = []
    for h in range(-72, 73):
        t = now + timedelta(hours=h)
        fut = h > 0
        k = 0.5 - 0.5 * math.cos((t.hour - 4) / 24 * 2 * math.pi)       # 0 at 04:00, 1 at 16:00
        temp = tn + (td - tn) * k + (dt if fut else 0)
        rh = rn + (rd - rn) * k + (drh if fut else 0)
        pr = (rain * (rf if fut else 1.0)) if t.hour in (15, 16, 17) else 0.0
        out.append(dict(time=t.strftime("%Y-%m-%dT%H:%M"), t=round(temp, 1), rh=round(min(100, max(5, rh)), 1), rain=round(pr, 1)))
    return out


# tuned fusion weights (pipeline/06 writes them after tuning on the calibration split)
try:
    _tuned = json.loads((MODELS / "crop_health_tuning.json").read_text())
    PRIOR_WEIGHT = float(_tuned.get("prior_weight", PRIOR_WEIGHT))
    HEALTHY_FLOOR = float(_tuned.get("healthy_floor", HEALTHY_FLOOR))
except Exception:
    pass
