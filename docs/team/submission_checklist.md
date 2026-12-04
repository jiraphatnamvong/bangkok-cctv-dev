# Submission checklist — due Sun 6 Dec 2026 (aim for Sat 5 Dec)

If the graders can't open the YouTube or Drive link, the project scores **0**. Test both in an incognito window.

## Package (course requirements)

- [ ] **Video** (≤ 15 min) on YouTube, Unlisted or Public — link: https://youtu.be/FxtO_bqcZHg
  - [ ] covers the data and our extra sources
  - [ ] covers each component with the diagram showing how they connect, plus results
  - [ ] includes a demo
- [x] **Slides as PDF** — `docs/slides/slides.pdf` (rebuild: `python -X utf8 docs/slides/make_figures.py`, then `xelatex slides.tex` twice in `docs/slides/`)
- [x] **Source code** — this repository, zipped without `data/` and `.venv/`
- [x] **Google Drive folder**, sharing set to *Anyone with the link → Viewer* — link: https://drive.google.com/drive/folders/1j8XWw2UX437XTPW77ndVY3tc-1R8JJLD (created 4 Dec, already shared this way)
- [ ] Drive link submitted on **MCV**
- [ ] Video posted in Discord **#project-showroom** with a short description (below)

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

## Discord post (copy, then add the link)

> **What makes Bangkok jam — and does anyone notice?** We turned 61,319 BMA CCTV photos into vehicle counts
> (YOLO11) and joined them with rain, OpenStreetMap places and 46k Traffy Fondue complaints. Wet roads remove a
> third of Bangkok's motorbikes within minutes; citizens complain during the rush hour, but where they complain
> follows malls and stations, not the worst jams. 🎥 https://youtu.be/FxtO_bqcZHg

## Final checks (integrator)

- [x] Every number in the slides matches `docs/findings.md`
- [ ] `python -m pipeline.flow --skip-detect` runs clean on a fresh clone with the data in `data/raw/`
- [x] All notebooks open with outputs visible
- [x] YouTube link plays in incognito
- [x] Drive link opens in incognito and shows every file
