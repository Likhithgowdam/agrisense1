# AgriSense

**Early warning for crop disease, pests and plant stress. AICUXORA 2027, Agriculture, PS-02: Early Crop Stress, Pest and Disease Risk Intelligence.**

Take a photo of a tomato leaf. AgriSense combines it with the local weather, the crop stage and what you see in the field, then says what the problem probably is, how sure it is, how urgent it is for the plot, and what to check or do next. It never tells anyone to spray on its own: unsure and serious cases go to an expert, whose answer comes back to the farmer.

**Try it:** https://agrisense-uvoj.onrender.com (free hosting: the first visit after a quiet spell takes about a minute to wake up). No account is needed to check a leaf. The 25 plots you see are clearly marked synthetic demo data.

![Live field](docs/screenshots/live.jpg)

## How it answers the problem statement

| Asked for | In AgriSense | Code |
|---|---|---|
| Image screening that copes with light, blur, occlusion and look-alikes | Photo quality check with a retake request, five views of each photo, a calibrated 10-class leaf model | `agrisense/leaf_yolo.py`, `agrisense/risk.py` |
| Image + weather + crop stage + field observations | Evidence fusion, with a photo-only and a combined score shown side by side | `agrisense/risk.py` |
| Disease or pest versus nutrient, heat or water stress | Separate plant-stress scores; the cause is called unclear when the data does not settle it | `agrisense/risk.py` |
| Risk forecast before damage spreads | Risk for each of the next 3 days from the hourly forecast where the plot (or the person) is | `agrisense/risk.py`, `server/app.py` |
| Confidence and uncertainty | High, medium or low with the reasons; low goes to an expert | `agrisense/risk.py` |
| Plot and village alerts, hotspots, scouting priority | Map, hotspot villages, ranked visit list and route | `agrisense/fieldbook.py` |
| Expert confirmation and feedback | Review queue; answers go to the farmer, warn plots within 5 km and become labelled training data | `agrisense/fieldbook.py`, `server/app.py` |
| Follow-up monitoring | Re-check dates; each new check says better, worse or the same | `agrisense/fieldbook.py` |
| Multilingual advice | English, Kannada and Hindi, written and read aloud | `agrisense/i18n.py` |
| Integrated pest management, no unsupported pesticide instructions | Scout, verify, sanitation and cultural steps first; chemicals only after an expert | `agrisense/risk.py` |
| Testing: image-only vs combined, per-class scores, false alerts, lead time, calibration, unseen fields | [docs/evaluation.md](docs/evaluation.md), also in the app under **How reliable is it?** | `pipeline/06_evaluate_crop_health.py` |

An Arduino sensor node, a crop advisor and a yield forecast are optional extras on the same server. Without an Arduino the sensor screen shows sample readings, which are never used in a crop-health check.

![Live field](docs/screenshots/live.jpg)

## Features

| Tab | What it does |
|---|---|
| **Crop health** | Early warning for stress, pests and disease: a leaf photo, the weather (Hutton days, wet hours, VPD), crop stage and field notes give a plot alert (green, yellow, orange, red) with IPM steps. Field map (2D, or a 3D field view built with three.js) with village hotspots and spread playback, a scouting route, an expert review queue, follow-ups that track better or worse, and farmer messages in English, Kannada and Hindi. **Today** gives the day-by-day risk for the next 3 days, the best hours to spray (dry for 6 hours after, light wind, 10–30 °C), the plots to visit first, and a plan to share on WhatsApp |
| **Live field** | Live readings every 2 s, irrigation advice that waits for forecast rain, disease-risk scores, anomaly detection and alerts |
| **History** | Every reading stored in a SQLite database. Filter by date, show anomalies only, export to CSV or Google Sheets |
| **Crop advisor** | Recommends the best of 22 crops from a soil test and the live climate (Random Forest, 99.3% accuracy), and explains why |
| **Yield forecast** | Predicts yield (t/ha) for any Indian district, crop and season (gradient boosting, R² 0.89 on unseen years), with drought what-ifs |
| **Leaf disease** | Upload or photograph a tomato leaf: names the disease (YOLO CNN, 97.7% on lab photos), maps the damage and suggests treatment |
| **Data engine** | The data pipeline at work: run a MapReduce job, compare CSV with Parquet, query everything with SQL |

Optional extras: a **Telegram bot** (via [n8n](https://n8n.io)) for status, weather, daily reports, alerts and leaf checks in the farmer's language, automatic **Google Sheets** sync, light and dark themes (a switch in the header), and an **installable phone app** (open the dashboard on a phone and choose *Install app* or *Add to Home screen*; it opens without signal and shows the last field map). There is also an **Android app (APK)** in [`android/`](android/README.md): it opens the online server by default and can be pointed at your own. GitHub builds the APK on every change (**Actions > Build the Android APK**).

| | |
|---|---|
| ![Crop advisor](docs/screenshots/crop.jpg) | ![Yield forecast](docs/screenshots/yield.jpg) |
| ![Leaf disease](docs/screenshots/leaf.jpg) | ![Data engine](docs/screenshots/data.jpg) |

## Quick start

You need **Python 3.11 to 3.13**.

```bash
git clone https://github.com/Likhithgowdam/agrisense1.git
cd agrisense1
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python server/app.py
```

The dashboard opens at **http://localhost:8000**. On the first start it builds the data lake from `data/raw` (about 20 seconds). The trained models are included, so nothing else needs training.

On Windows you can instead double-click `setup_windows.bat` once, then `start_demo.bat`.

Useful options:

```bash
python server/app.py --sim            # ignore any Arduino and show sample readings
python server/app.py --port COM5      # use a specific serial port (/dev/ttyUSB0 on Linux)
python server/app.py --host 0.0.0.0   # open the dashboard from a phone on the same Wi-Fi
```

The badge in the header shows **Arduino on COMx** (green) or **No sensor connected** (amber). Plug the board in while the server runs and it switches over within a few seconds.

## Put it online

- **Server:** a free Docker web service on [Render](https://render.com), described by `render.yaml` (New > Blueprint > pick this repo). It rebuilds on every push to `main`. The free plan has 512 MB of memory and sleeps after 15 quiet minutes.
- **Database:** add the `MONGODB_URI` and `ADMIN_PASSWORD` values in Render so plots, checks and reviews are kept in MongoDB Atlas and survive restarts. Step by step: [docs/DEPLOY_ATLAS.md](docs/DEPLOY_ATLAS.md).
- **Health check:** `/api/health` shows the database in use and how many records it holds.
- **Tests:** `pip install -r requirements-dev.txt`, then `python -m pytest -q tests`. They use temporary databases, and GitHub runs them on every push.

Anyone can check a leaf without an account. A farmer can make a free account to get **My farm**: their own plots, checks and expert replies, which only they and the experts can see. Experts and admins sign in to review checks and change settings.

## Hardware (optional)

| Part | Connects to |
|---|---|
| Arduino Nano | USB to the computer |
| DHT11 (air temperature + humidity) | data pin **D2** |
| DS18B20 waterproof probe (soil temperature) | data pin **D3**, plus a **4.7 kΩ resistor** from data to 5V |
| Analog soil moisture sensor | **A0** |

![Wiring](docs/wiring.png)

1. In the Arduino IDE, install the libraries **DHT sensor library** (Adafruit), **OneWire** and **DallasTemperature**.
2. Open `firmware/agri_sensor_node/agri_sensor_node.ino`, choose **Arduino Nano** (for most clones: *ATmega328P (Old Bootloader)*) and upload.
3. The Serial Monitor at 9600 baud should show one JSON line every 2 seconds. Close it before starting the server.
4. On the **Live field** tab, calibrate the soil sensor once: *Set dry point* in air, *Set wet point* in water.

## How it works

```mermaid
flowchart LR
  subgraph Batch["Batch layer: history"]
    R[Raw CSVs<br/>crop stats, soil tests] --> I[Chunked ingest<br/>+ cleaning]
    I --> L[(Parquet lake<br/>partitioned by state)]
    L --> M[MapReduce / Spark]
    L --> T[Model training]
  end
  subgraph Speed["Speed layer: live"]
    A[Arduino<br/>every 2 s] --> Q[Quality rules +<br/>anomaly model]
    Q --> W[(SQLite<br/>warehouse)]
  end
  T --> S[FastAPI server]
  W --> S
  M --> S
  S --> D[Dashboard<br/>WebSocket]
  S --> B[Telegram bot<br/>via n8n]
  S --> G[Google Sheets]
```

- **Ingest:** the 15 MB crop CSV is read in 40,000-row chunks, cleaned (18,452 bad rows removed) and written as Parquet, one folder per state.
- **Live stream:** each reading is checked against sensor limits, scored by an anomaly model (robust covariance), stored in SQLite and pushed to the browser over a WebSocket.
- **Decisions:** irrigation and disease-risk rules use the live readings and the Open-Meteo forecast. The three ML models are trained offline and loaded at start-up.

## Models

| Model | Data | Method | Result (on data it never saw) |
|---|---|---|---|
| Crop recommendation | 2,200 soil and climate records, 22 crops | Random Forest, chosen from 6 algorithms | 99.3% accuracy |
| Yield forecast | 2.27 lakh district records, 1997–2015 | Histogram gradient boosting, trained on 1997–2011 and tested on 2012–2015 | R² 0.888 (baseline 0.851), median error 15.4% |
| Leaf disease | 3,199 tomato lab photos + PlantDoc field photos, 10 classes | YOLO11n-cls CNN retrained on lab and field photos, temperature-calibrated, exported to ONNX (6 MB, runs on CPU) | 97.7% on lab photos, 57.4% on real field photos (lab-only model: 25.5%) |

Metrics for every model are in `models/*_metrics.json` and on the **Data engine** tab.

### Crop health evaluation

`python pipeline/06_evaluate_crop_health.py` tests the whole crop-health engine on photos it never saw and writes `docs/evaluation.md` (also shown on **Crop health > How reliable is it?**):

| Check | Result |
|---|---|
| Calibration on field photos | expected calibration error 0.255 → 0.073 |
| Photo damage | dark 95%, bright 96%, half-covered 88%, JPEG 82%; blurred photos 52%, but 99% of them are caught by the photo check and asked to retake |
| Answer only when sure | 42% of field photos answered without an expert, 75% right among those; the rest go to the expert queue |
| Adding weather to the photo | accuracy 55.6% → 63.1%, F1 0.546 → 0.619 |
| Disease vs plant stress | about 80% of abiotic stress recognised; 0.5% of diseases mistaken for stress |
| Late blight lead time | 86% detected at the 0.65 risk threshold, median 8 days before the outbreak |

## Rebuilding from the raw data

Everything below is optional; the repository already contains the trained models.

```bash
python build_all.py                          # data lake -> MapReduce analytics -> crop, yield and fallback leaf models
python pipeline/04_fetch_weather.py          # download 19 years of weather per state and retrain yield (needs internet)
python pipeline/05_train_leaf_yolo.py        # retrain the leaf model (needs the leaf photos, see below)
python pipeline/spark_job.py                 # the same analytics on Apache Spark (pip install pyspark, Java 17)
```

The leaf training photos (about 59 MB) are not in the repository. To retrain, download the tomato classes of [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) into `data/raw/leaves/` (one folder per class). The 20 photos in `samples/leaves` are enough to try the model.

## Telegram bot (optional)

The bot is an n8n workflow: `docs/n8n_agrisense_bot.json`.

| Send | Reply |
|---|---|
| `/status` | live readings, irrigation advice and disease risk |
| `/weather` | weather at the field now, today and tomorrow |
| `/report` | yesterday's summary, alerts and what to do today (also sent daily at 7 AM) |
| `/alerts on` or `/alerts off` | start or stop automatic alerts |
| a leaf photo (a caption such as the plot name is kept) | the plot alert and IPM steps in the farmer's language, with the damage map; unsure cases go to the expert queue and the expert's answer comes back in the chat |
| `/kannada`, `/hindi`, `/english` | answer in that language (otherwise the Telegram app language is used) |

1. In Telegram, message **@BotFather**, send `/newbot` and copy the token.
2. Start AgriSense and n8n (`npx n8n`), then open http://localhost:5678.
3. Import `docs/n8n_agrisense_bot.json`, paste the token into the **Bot settings** node, and publish the workflow. Keep only one copy active.
4. Send `/start`, then `/alerts on` to your bot.

The workflow polls Telegram every 2 seconds, so it works on `localhost` without a public URL.

## Google Sheets (optional)

On the **History** tab, open **Google Sheets** and follow the steps: paste the generated Apps Script into a new sheet, deploy it as a web app, and paste its URL back. New readings are then appended automatically.

## Usage analytics (optional)

AgriSense can report how it is used to [PostHog](https://posthog.com), so a pilot can show how many leaf checks were done, through which channel (web, Android app, Telegram), how many went to an expert and how quickly they were reviewed. It is off until you add a project token in `data/posthog.json` (kept out of git):

```json
{"key": "phc_your_project_token", "host": "https://us.i.posthog.com"}
```

or set `POSTHOG_KEY` and `POSTHOG_HOST`. Events carry outcomes only: screen names, check results (disease, alert level, confidence), review verdicts, route length and theme. No names, phone numbers, chat ids, photos, locations or message text are sent; clicks are not autocaptured and sessions are not recorded. Browsers with Do Not Track on, or a page opened with `?analytics=off`, send nothing.

| Event | Sent by | When |
|---|---|---|
| `crop_check_done` | server | every saved check, from the web, the app or Telegram |
| `expert_review_done` | server | an expert confirms, corrects or rejects a report |
| `screen_viewed` | page | the screen changes (Today, Check, Plots, Review, …) |
| `farmer_message_used` | page | Listen, Copy, Share, WhatsApp or Telegram on a farmer message |
| `scouting_route_planned` | page | a route is planned |
| `map_view_changed`, `theme_changed`, `demo_villages_loaded` | page | as named |

## Project structure

```
agrisense/
├── android/               Android app (APK): Kotlin, opens the dashboard with camera, location, speech and share
├── server/
│   ├── app.py               FastAPI server: serial reader, WebSocket, REST API
│   └── static/              the dashboard (index.html, Chart.js, Leaflet), 3D field view (field3d.js, three.js), phone-app manifest and service worker
├── agrisense/               Python package
│   ├── models.py            train and load the ML models
│   ├── rules.py             irrigation, disease-risk and data-quality rules
│   ├── anomaly.py           anomaly detection for the sensor stream
│   ├── warehouse.py         SQLite storage, backups, CSV export
│   ├── bigdata.py           Data engine tab: pruning, benchmarks, compaction, SQL console
│   ├── mrjob.py             the MapReduce job
│   ├── leaf_yolo.py         YOLO leaf model (ONNX Runtime)
│   ├── risk.py              crop-health engine: photo check, weather risk, crop stage, fusion, alert level, IPM steps
│   ├── fieldbook.py         plots, field reports, outbreak warnings, map and follow-ups
│   ├── db.py                MongoDB Atlas online, a local JSON file offline
│   ├── auth.py              farmer, expert and admin accounts
│   ├── i18n.py              farmer messages in English, Kannada and Hindi
│   ├── datasets.py          the fixed lab and field photo splits used for training and evaluation
│   ├── demo_field.py        synthetic demo villages (clearly marked) for trying the map
│   ├── alerts.py            alert cooldowns and delivery
│   └── gsheets.py           Google Sheets sync
├── pipeline/                ingest, analytics, weather download, model training, Spark job
├── firmware/                Arduino sketch
├── models/                  trained models and their metrics
├── data/raw/                source datasets
├── data/analytics/          precomputed analytics and data-quality report
├── samples/leaves/          20 test leaf photos
├── tests/                   server tests (sign-in, privacy, database, API)
├── docs/                    wiring diagram, screenshots, n8n workflow
└── build_all.py             rebuild the lake, analytics and models
```

Files created at runtime and kept out of git (see `.gitignore`): the Parquet lake, the SQLite database and its backups, sensor calibration, and the Telegram and Google Sheets settings.

## Data sources

- District-wise crop production statistics, Government of India ([data.gov.in](https://data.gov.in)), 1997–2015, and the crop recommendation dataset, both as published in [Harvestify](https://github.com/Gladiator07/Harvestify)
- [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) leaf images (Hughes and Salathé), tomato subset
- [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) real field leaf photos (Singh et al., 2020), tomato subset
- Icons: [Phosphor Icons](https://phosphoricons.com) (MIT); map: [Leaflet](https://leafletjs.com) with © OpenStreetMap tiles; 3D view: [three.js](https://threejs.org) (MIT)
- Weather forecast from [Open-Meteo](https://open-meteo.com); historical weather from ERA5 (Copernicus / ECMWF) via Open-Meteo and from [NASA POWER](https://power.larc.nasa.gov)

## Open-source software and models

| Used for | Project | Licence |
|---|---|---|
| Leaf model | [Ultralytics YOLO11n-cls](https://github.com/ultralytics/ultralytics), pretrained on ImageNet, fine-tuned by us | AGPL-3.0 |
| Running and training models | ONNX Runtime (MIT), scikit-learn (BSD-3), scikit-image (BSD-3), NumPy (BSD-3), pandas (BSD-3), Apache Arrow (Apache-2.0) | |
| Server | FastAPI (MIT), Uvicorn (BSD-3), PyMongo (Apache-2.0), Mongomock (ISC), Pillow (MIT-CMU), pySerial (BSD-3) | |
| Page | Chart.js (MIT), Leaflet (BSD-2), three.js (MIT), Phosphor Icons (MIT), Archivo font (OFL-1.1) | |

The fine-tuned weights `models/leaf_yolo.onnx` and `models/leaf_yolo_lab.onnx` come from Ultralytics YOLO11 and stay under **AGPL-3.0**. Our own code is MIT.

## Limitations

- The leaf model is right on about 57% of real field photos (98% on lab photos). The engine therefore answers alone only when it is confident and the answer stays the same across several views of the photo; everything else goes to an expert.
- Weather-driven disease risk uses published rules (Hutton criteria, leaf-wetness hours), not a model trained on local outbreak records.
- The DHT11 is a low-cost sensor (±2 °C, ±5% humidity), and resistive soil probes corrode over time.
- Historical weather is a state-level average, and the crop records end in 2015.
- N, P, K and pH come from a soil test card, not from a sensor.

## License

[MIT](LICENSE) for our own code. The leaf model weights are AGPL-3.0 (see above); datasets keep their own terms.

## Photo credits

Background photos are from Unsplash (free to use under the Unsplash License). Photographers and links are in `server/static/photos/CREDITS.txt`.
