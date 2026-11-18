# Bangkok CCTV — what makes Bangkok jam, and does anyone notice?

DSDE 2110403 (2026/1) group project. We turn **61,319 raw BMA traffic-camera photos** (100 cameras,
25–31 Aug 2026) into a clean table of vehicle counts, join it with **four scraped/API sources**, analyse
when and where Bangkok jams, and show it in an interactive dashboard.

<!-- FINDINGS:START -->
## Findings

Full numbers and caveats: [`docs/findings.md`](docs/findings.md).

1. **When — rain.** On a wet road (detected in the photo itself), **motorbikes drop 37 %** [−46, −27] while cars
   drop only 10 %, matched within camera, hour and day type. They vanish within minutes and are back in ~1 hour.
   The scraped 9 km weather model was too smeared to see this — the cameras were the better rain gauge.
2. **Where — places.** Cameras fall into morning-rush, all-day and evening-rush roads. Schools and malls nearby do
   *not* change the timing; markets and bus stops nearby raise the motorbike share (ρ ≈ 0.35).
3. **Does anyone notice — complaints.** Traffy Fondue traffic complaints peak in the same rush hours (ρ = 0.56), but
   *where* people complain follows malls and rail stations (ρ ≈ 0.5), not the fullest roads (ρ = 0.08).

| Team | |
|---|---|
| Jiraphat Namvong | pipeline · rain |
| Phatthapol Saksermkiat | rain |
| Nontapat Intarasuksri | detection model · places |
| Kongpob Saengkaew | places · integration |
| Tanakrit Soontornwetchaphong | dashboard · complaints |
| Khetsopon Krongyhut | complaints |
<!-- FINDINGS:END -->

## How the parts connect

```
            ┌──────────────────────── Data engineering (Prefect flow: pipeline/flow.py) ────────────────────────┐
 Drive zip ─┼─► [1] ingest & catalogue ─► [2] quality checks ─► [3] YOLO11 detection ─┐                        │
 (61k JPG)  │       file name → camera,     blank / offline /       cars, motorbikes,   │                        │
            │       time, size, MD5         corrupt / frozen        buses, trucks       ├─► [4] feature tables ──┼─► DuckDB + Parquet
            │                         [2b] OCR clock check    [3b] CLIP wet-road score ─┤    join by camera,     │        │
 APIs ──────┼─► Open-Meteo weather + air quality · OSM Overpass places · Traffy Fondue ─┘    time and distance   │        │
 (scraping) └────────────────────────────────────────────────────────────────────────────────────────────────────┘        │
                                                                                                                           ▼
                                   Data science: notebooks/01–06  ──►  findings  ──►  Streamlit dashboard (dashboard/app.py)
```

| Component (course rubric) | Where |
|---|---|
| 1 · Data engineering | `pipeline/` (ingest, quality, OCR check, detection, wet-road scoring, features), orchestrated by `pipeline/flow.py` (Prefect); Airflow version in `airflow/dags/` |
| Required task · scraping (Option A, 4 sources) | `scraping/weather.py` (Open-Meteo weather + air quality), `scraping/osm.py` (OpenStreetMap Overpass), `scraping/traffy.py` (Traffy Fondue) |
| 2 · Data science | `notebooks/01`–`06` (sources in `notebooks/src/`), shared code in `analysis/` |
| 3 · BI dashboard | `dashboard/app.py` (Streamlit) |
| 4 · Insights | `docs/findings.md`, slides in `docs/slides/`, video script in `docs/video_script.md` |

## Repository layout

```
pipeline/        DE steps: config, ingest, quality, ocr_check, detect, wetness, features, flow (Prefect)
scraping/        extra data sources: weather (+air), osm, traffy, shared http helper
analysis/        shared analysis code (topics, plot style) used by notebooks and dashboard
notebooks/       01_data_audit, 02_detection_accuracy, 03_city_patterns, 04_rain, 05_places, 06_complaints
                 (.ipynb, executed); src/ = the .py sources
dashboard/       Streamlit app
airflow/dags/    the same pipeline as an Airflow DAG
tools/           py2nb: build + run a notebook from its .py source; nbdump: print a notebook's outputs
tests/           unit tests for parsing, counting and flags (python -m pytest -q)
docs/            data dictionary, findings, slides, video script, team plan, figures
data/            raw/ interim/ processed/ external/ labels/  (only labels/ is in git)
```

## Run it from scratch

Requires Python 3.12 and ~5 GB free disk. An NVIDIA GPU makes detection take ~25 minutes instead of hours.

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt          # macOS/Linux: .venv/bin/pip
```

1. Put the course files in `data/raw/`: `cctv_images.zip` and `cctv_info.csv`
   (from the course Google Drive folder; `gdown <file-id> -O data/raw/<name>` works).
2. Run the whole pipeline (unzip → catalogue → quality → detection → wet-road scoring → 4 sources → joined tables → DuckDB):

```bash
.venv/Scripts/python -X utf8 -m pipeline.flow
```

   Useful variants: `--skip-detect` (reuse detections), `--skip-scrape` (reuse downloaded sources).
   Each step also runs on its own, e.g. `python -m pipeline.detect --cameras 11,18,26` (one teammate's cameras).

3. OCR clock check (optional, ~5 min on GPU): add `--with-ocr`, or run `python -X utf8 -m pipeline.ocr_check`
4. Rebuild the notebooks: `python -X utf8 -m tools.py2nb notebooks/src/*.py`
5. Dashboard:

```bash
.venv/Scripts/streamlit run dashboard/app.py
```

`-X utf8` matters on Windows: file names are Thai.

## Data notes

* Capture time and camera come from the **file name**. The clock printed on the image is not used:
  OCR shows several cameras' clocks are set to the wrong year or month (notebook 01).
* 0.9 % of frames are unusable (offline cards, cut-off JPEGs) and are flagged, not deleted.
* Vehicle counts are a **lower bound** (small, far-away vehicles are missed); all comparisons are made
  within a camera, against its own normal level (notebook 02).
* Weather is a ~9 km model grid, not a rain gauge at each junction.
* See `docs/data_dictionary.md` for every table and column.
