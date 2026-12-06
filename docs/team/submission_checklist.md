# Submission checklist — due Sun 6 Dec 2026 (aim for Sat 5 Dec)

If the graders can't open the YouTube or Drive link, the project scores **0**. Test both in an incognito window.

## Package (course requirements)

- [x] **Video** (≤ 15 min) on YouTube, Unlisted or Public — link: https://youtu.be/FxtO_bqcZHg
  - [x] covers the data and our extra sources
  - [x] covers each component with the diagram showing how they connect, plus results
  - [x] includes a demo
- [x] **Slides as PDF** — `docs/slides/slides.pdf` (rebuild: `python -X utf8 docs/slides/make_figures.py`, then `xelatex slides.tex` twice in `docs/slides/`)
- [x] **Source code** — this repository, zipped without `data/` and `.venv/`
- [x] **Google Drive folder**, sharing set to *Anyone with the link → Viewer* — link: https://drive.google.com/drive/folders/1j8XWw2UX437XTPW77ndVY3tc-1R8JJLD (created 4 Dec, already shared this way)
- [x] Drive link submitted on **MCV** — submitted 6 Dec
- [x] Video posted in Discord **#project-showroom** with a short description (below) — posted 6 Dec

## What goes in the Drive folder

```
Bangkok-CCTV-fit_transform67/     (group name: fit_transform67)
  README.pdf or README.md       (copy of the repo README, with the two links at the top)
  slides.pdf
  source_code.zip               (repo without data/ and .venv/)
  notebooks/                    (the executed .ipynb files, so graders can read results without running)
  sample_outputs/               (camera_summary.parquet + image_features.parquet, ~10 MB — optional)
  data/                         (already there: the team data bundle zip + its README, for teammates)
```

Make the zip from the repo root (PowerShell):

```powershell
Compress-Archive -Path pipeline, scraping, analysis, notebooks, dashboard, airflow, tools, docs, data/labels, README.md, requirements.txt, .gitignore -DestinationPath ../source_code.zip
```

## Discord post (as posted in #project-showroom, 6 Dec)

```
## fit_transform67 — What Makes Bangkok Jam? And Does Anyone Notice?

We turned 61,319 Bangkok traffic-camera photos from 100 cameras into vehicle counts. We then combined them with weather, map and Traffy Fondue complaint data to find when and where Bangkok jams, and whether people notice.

**Video:** https://youtu.be/FxtO_bqcZHg

### Members
- 6833029721 Jiraphat Namvong
- 6833195121 Phatthapol Saksermkiat
- 6833131021 Nontapat Intarasuksri
- 6833009121 Kongpob Saengkaew
- 6833103421 Tanakrit Soontornwetchaphong
- 6833022221 Khetsopon Krongyhut
```

Attached image: `docs/slides/cover.png` (page 1 of `slides.pdf`, 1920 × 1080).

## Final checks (integrator)

- [x] Every number in the slides matches `docs/findings.md`
- [ ] `python -m pipeline.flow --skip-detect` runs clean on a fresh clone with the data in `data/raw/`
- [x] All notebooks open with outputs visible
- [x] YouTube link plays in incognito
- [x] Drive link opens in incognito and shows every file
