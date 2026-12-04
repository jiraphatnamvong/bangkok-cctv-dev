# Plan to submission — Wed 18 Nov → Sat 5 Dec 2026

**Goal:** submit a complete package on **Sat 5 Dec** (Sun 6 Dec is the course deadline and our buffer), with every
teammate able to run the project and present their own part.

The project already runs end to end (pipeline, 4 sources, 6 notebooks, dashboard, slides, video script). What's left
is getting everyone set up, making the evidence stronger, then locking and recording.

**Notion:** [Project Summary](https://app.notion.com/p/414abddfb6c481a4aa14cc18b9a4cdb9) ·
[Group Game Plan](https://app.notion.com/p/414abddfb6c481358522e17d821b2818)

## Milestones

| Date | Milestone | Done when |
|---|---|---|
| **Thu 19 Nov** | Repo unfrozen, data bundle shared | All-clear posted in Discord with the bundle link and setup steps |
| **Sun 22 Nov** | Everyone set up | All 6 have posted "✓ ready" from `python -m tools.data check`; first team sync held |
| **Sun 29 Nov** | Improvements merged | Each pair's improvement is merged; extra hand labels in; second sync held |
| **Wed 2 Dec** | **Feature freeze** | Final numbers in `docs/findings.md`; slides rebuilt; no more code changes |
| **Thu 3 Dec** | Full dry run | Whole team runs the video once with a timer, under 15:00 |
| **Fri 4 Dec** | Recorded | Every part and the live demo recorded |
| **Sat 5 Dec** | **Submitted** | Video unlisted on YouTube, Drive folder public-view, MCV submitted, Discord post; both links tested in incognito |

## Phase 0 · Wed 18 – Thu 19 Nov · Data bundle and unfreeze (Jiraphat)

- [x] Build the data bundle (`python -m tools.data build`, 91 MB) and test it in a fresh copy
- [ ] Commit and push the bundle tools, README quick start and this plan
- [ ] Upload `dist/bangkok-cctv-data-v1.zip` to the team Drive folder (viewer access for the team)
- [ ] Post the all-clear in Discord: bundle link, 3 setup steps, this plan

## Phase 1 · Fri 20 – Sun 22 Nov · Everyone set up, everyone owns a part

| Task | Who | Done when |
|---|---|---|
| Accept the GitHub invite, clone, install core requirements, install the bundle | everyone | `tools.data check` prints **✓ ready**; post a screenshot in Discord |
| Open the dashboard and click through all 6 tabs | everyone | You can explain your tab in one minute |
| Re-run your own notebook (see the table below) | everyone | It runs top to bottom with no errors |
| Make 5 label sheets of 30 new photos each from the bundle sample | Nontapat | Sheets shared in Drive by **Fri 20 Nov** |
| Label your 30 photos (cars, motorbikes, buses/trucks) | everyone | Sheet filled by **Sun 22 Nov** |
| ~~Send the TA our open questions~~ ✓ answered: video **at most 15 min**; **pretrained models (YOLO, CLIP) are allowed**; **Streamlit is fine** for the dashboard | Kongpob | Done; answers also logged in the [Notion Game Plan](https://app.notion.com/p/414abddfb6c481358522e17d821b2818) |
| Team sync, 45 min (Sunday evening) | Kongpob runs it | Everyone set up; each pair has picked one improvement |

## Phase 2 · Mon 23 – Sun 29 Nov · Make the evidence stronger

Each pair makes **one** improvement on its own branch, opens a pull request, and gets it reviewed by someone from
another pair.

| Pair | Improvement (pick one) | Done when |
|---|---|---|
| Rain — Jiraphat + Phatthapol | Add PM2.5 / air quality as a second weather factor, **or** report the rain effect separately for weekdays and weekends | Notebook 04 updated; numbers in `findings.md` |
| Places — Nontapat + Kongpob | Use OSM road class and lane count as a control (does the motorbike–market link hold on primary roads only?) | Notebook 05 updated; numbers in `findings.md` |
| Complaints — Tanakrit + Khetsopon | Search complaint text for "รถติด" (traffic jam) and test whether those complaints follow congestion better | Notebook 06 updated; numbers in `findings.md` |
| Model — Nontapat | Merge everyone's labels into `data/labels/`; re-run notebook 02 with ~180 labelled photos and two labellers | New accuracy table in `findings.md` and slide 6 |
| Dashboard — Tanakrit | Add each pair's new result to its tab | Dashboard runs with no errors (`AppTest` or by hand) |
| Integrator — Kongpob | Keep `findings.md`, slides and video script in step with the merged results | Every number on a slide appears in `findings.md` |

**Sun 29 Nov sync:** decide what goes in the final story; anything not merged by then is dropped.

## Phase 3 · Mon 30 Nov – Wed 2 Dec · Lock everything

| Task | Who | Done when |
|---|---|---|
| Rebuild tables, notebooks and slide charts from `main` | Jiraphat | `python -m pipeline.features`, `tools.py2nb notebooks/src/*.py`, `docs/slides/make_figures.py`, then `xelatex slides.tex` twice, all clean |
| Final numbers and wording | Kongpob | `findings.md`, slides and script agree |
| Rehearse your part alone with a timer | everyone | Your part fits its time slot in `docs/video/video_script.md` |
| **Feature freeze, Wed 2 Dec 23:59** | everyone | No code or number changes after this |

## Phase 4 · Thu 3 – Sat 5 Dec · Record and submit

| Task | Who | Done when |
|---|---|---|
| Full dry run, whole team, timed | everyone | Under 15:00 (aim 14:30) |
| Record each part (OBS or Zoom, 1080p) | each speaker | File in the Drive "recordings" folder by **Fri 4 Dec** |
| Record the live demo | Tanakrit | Demo steps from `docs/video/video_script.md` work first time |
| Edit, upload to YouTube as **Unlisted** | Kongpob | Plays in an incognito window |
| Build the Drive folder (slides PDF, source zip, executed notebooks, README with both links) | Jiraphat | Opens in incognito; "anyone with the link → viewer" |
| Submit on MCV and post in Discord `#project-showroom` | Kongpob | Done by **Sat 5 Dec**; checklist in `docs/team/submission_checklist.md` all ticked |

## Who owns what

| Part | Owner(s) | Start with | In the video |
|---|---|---|---|
| Pipeline (steward) | Jiraphat Namvong | `pipeline/`, `docs/data_dictionary.md`, `tools/data.py` | pipeline diagram, quality (1.5 min) |
| Rain | Jiraphat Namvong + Phatthapol Saksermkiat | `scraping/weather.py`, `pipeline/wetness.py`, `notebooks/04_rain.ipynb` | finding 1 (3 min) |
| Model (steward) | Nontapat Intarasuksri | `pipeline/detect.py`, `notebooks/02_detection_accuracy.ipynb`, `data/labels/` | how counts are made (1.5 min) |
| Places | Nontapat Intarasuksri + Kongpob Saengkaew | `scraping/osm.py`, `notebooks/05_places.ipynb` | finding 2 (3 min) |
| Dashboard (steward) | Tanakrit Soontornwetchaphong | `dashboard/app.py`, `analysis/style.py` | live demo (2.5 min) |
| Complaints | Tanakrit Soontornwetchaphong + Khetsopon Krongyhut | `scraping/traffy.py`, `notebooks/06_complaints.ipynb` | finding 3 (3 min) |
| Integrator | Kongpob Saengkaew | `docs/findings.md`, `docs/slides/`, `docs/video/video_script.md`, `docs/team/submission_checklist.md` | intro and wrap-up (1 min) |

## How we work on GitHub (after the all-clear)

- **Never push to `main` directly.** Work on a branch named `<your-name>/<topic>`, e.g. `khetsopon/rot-tid-keywords`.
- Commit messages follow Conventional Commits: `feat: …`, `fix: …`, `docs: …`, `refactor: …`, `test: …`.
- Open a pull request; someone from **another pair** reviews it before it is merged.
- Before asking for review: `python -m pytest -q` passes and your notebook runs top to bottom.
- **Never commit data** (photos, Parquet, zips). If you change data, tell Jiraphat; he rebuilds the bundle as v2.
- Pull `main` before you start each work session, so you're not working on old code.

## Risks and what we do

| Risk | Fallback |
|---|---|
| Someone can't install Python packages | Pair with your partner on their laptop for Phase 1; Jiraphat helps in the Sunday sync |
| A public API (Traffy, Overpass) is down when someone re-scrapes | Don't re-scrape: the bundle already has all source data |
| An improvement isn't ready by Sun 29 Nov | Drop it; the current findings already stand |
| The video runs over 15:00 | Cut the live demo to 90 seconds and the city-rhythm slide |
| Graders can't open a link (score 0) | Kongpob tests both links in incognito on Sat 5 Dec before submitting |
