# Submission checklist — due Sun 6 Dec 2026 (aim for Sat 5 Dec)

If the graders can't open the YouTube or Drive link, the project scores **0**. Test both in an incognito window.

## Package (course requirements)

- [ ] **Video** (≤ 15 min) on YouTube, Unlisted or Public — link: ____________
  - [ ] covers the data and our extra sources
  - [ ] covers each component with the diagram showing how they connect, plus results
  - [ ] includes a demo
- [ ] **Slides as PDF** — `docs/slides/slides.pdf` (rebuild: `python -X utf8 docs/slides/make_figures.py`, then `xelatex slides.tex` twice in `docs/slides/`)
- [ ] **Source code** — this repository, zipped without `data/` and `.venv/`
- [ ] **Google Drive folder**, sharing set to *Anyone with the link → Viewer* — link: ____________
- [ ] Drive link submitted on **MCV**
- [ ] Video posted in Discord **#project-showroom** with a short description (below)

## What goes in the Drive folder

```
Bangkok-CCTV-<group>/
  README.pdf or README.md       (copy of the repo README, with the two links at the top)
  slides.pdf
  source_code.zip               (repo without data/ and .venv/)
  notebooks/                    (the executed .ipynb files, so graders can read results without running)
  sample_outputs/               (camera_summary.parquet + image_features.parquet, ~10 MB — optional)
```

Make the zip from the repo root (PowerShell):

```powershell
Compress-Archive -Path pipeline, scraping, analysis, notebooks, dashboard, airflow, tools, docs, data/labels, README.md, requirements.txt, .gitignore -DestinationPath ../source_code.zip
```

## Discord post (copy, then add the link)

> **What makes Bangkok jam — and does anyone notice?** We turned 61,319 BMA CCTV photos into vehicle counts
> (YOLO11) and joined them with rain, OpenStreetMap places and 46k Traffy Fondue complaints. Wet roads remove a
> third of Bangkok's motorbikes within minutes; citizens complain during the rush hour, but where they complain
> follows malls and stations, not the worst jams. 🎥 <YouTube link>

## Final checks (integrator)

- [ ] Every number in the slides matches `docs/findings.md`
- [ ] `python -m pipeline.flow --skip-detect` runs clean on a fresh clone with the data in `data/raw/`
- [ ] All notebooks open with outputs visible
- [ ] YouTube link plays in incognito
- [ ] Drive link opens in incognito and shows every file
