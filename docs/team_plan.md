# Team plan — who presents and owns what

Based on the Notion **Group Game Plan** (draft pairs of 12 Nov 2026). The whole project is built and runs end
to end, so each person's job now is to **understand, check and present** their part, and to extend it if they
want (ideas below). Swap names freely — the parts are independent.

| Part | Owner(s) | Files to know | Present in the video | Extend if time allows |
|---|---|---|---|---|
| Pipeline (steward) | Jiraphat Namvong | `pipeline/` (ingest, quality, features, flow), `docs/data_dictionary.md` | pipeline diagram, quality funnel (1.5 min) | run the Airflow DAG in the course Docker setup |
| Topic 1 · Rain | Jiraphat Namvong + Phatthapol Saksermkiat | `scraping/weather.py`, `pipeline/wetness.py`, `notebooks/04_rain.ipynb` | rain finding + event study (3 min) | add PM2.5 / air quality as a second weather factor |
| Model (steward) | Nontapat Intarasuksri | `pipeline/detect.py`, `notebooks/02_detection_accuracy.ipynb`, `data/labels/` | how counts are made + accuracy (1.5 min) | label 30 more photos each (see `data/labels/README.md`) |
| Topic 2 · Places | Nontapat Intarasuksri + Kongpob Saengkaew | `scraping/osm.py`, `notebooks/05_places.ipynb` | clusters + place tests (3 min) | add road width / lane count as a covariate |
| Dashboard (steward) | Tanakrit Soontornwetchaphong | `dashboard/app.py`, `analysis/style.py` | live demo (2.5 min) | deploy to Streamlit Community Cloud (needs the team's OK — it makes the app public) |
| Topic 3 · Complaints | Tanakrit Soontornwetchaphong + Khetsopon Krongyhut | `scraping/traffy.py`, `notebooks/06_complaints.ipynb` | complaints finding (3 min) | read complaint text for "รถติด" (traffic jam) keywords |
| Integrator | Kongpob Saengkaew | `docs/findings.md`, `docs/slides/`, `docs/video_script.md`, `docs/submission_checklist.md` | intro + wrap-up (1 min) | final link checks in an incognito window |

## Everyone, before recording

1. Run the dashboard once (`streamlit run dashboard/app.py`) and click through all tabs.
2. Read `docs/findings.md` — every number in the video comes from there.
3. Be able to explain the pipeline diagram in the README in one minute (the Game Plan rule).

## Timeline from today (18 Nov) to the deadline (Sun 6 Dec)

| Dates | Goal |
|---|---|
| 18–22 Nov | Everyone reads their part, re-runs their notebook, asks questions; extra labels (30 each) |
| 23–29 Nov | Optional extensions; re-run `python -m pipeline.flow --skip-detect` and the notebooks if anything changes |
| 30 Nov–2 Dec | Feature freeze Wed 2 Dec; final slides |
| 3–5 Dec | Record the video (script in `docs/video_script.md`), upload unlisted to YouTube, build the Drive folder |
| Sat 5 Dec | Submit on MCV + Discord `#project-showroom` post; Sunday 6 Dec is buffer |
