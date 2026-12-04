# docs — what's where

| Path | What it is | Who keeps it up to date |
|---|---|---|
| [`findings.md`](findings.md) | Every result and number, with caveats. The slides and the video script copy their numbers from here. | Integrator |
| [`data_dictionary.md`](data_dictionary.md) | Every table and column the pipeline writes | Pipeline steward |
| `figures/` | Charts saved by the notebooks (`notebooks/01`–`06`); the path is set in `pipeline/config.py` | written by the notebooks |
| [`slides/`](slides/) | The presentation: `slides.tex` → `slides.pdf`. Slide charts are in `fig/` (made by `make_figures.py`), screenshots and photos are in `img/` | Integrator |
| [`slides/beginner/`](slides/beginner/) | A 44-slide "how we did it" deck for someone who has never seen the project. It follows one real photo (camera 75, Sat 29 Aug 12:00) through every step and shows real table rows. `beginner_slides.tex` → `beginner_slides.pdf`; its own charts in `img/` come from `make_figures.py` (needs the full dataset) | Jiraphat |
| [`video/video_script_th.md`](video/video_script_th.md) | The video script (≤ 15 min), in Thai: who speaks when, every line as a bullet, what to point at, the demo steps. **This is the master copy.** | Integrator |
| [`video/video_script.md`](video/video_script.md) | The same script in English, translated line by line. Change the Thai one first, then copy the change here. | Integrator |
| [`team/team_plan.md`](team/team_plan.md) | Milestones, tasks and who owns which part | everyone |
| [`team/submission_checklist.md`](team/submission_checklist.md) | What to hand in, and the checks before submitting | Integrator |

## Rebuild the slides

From the repo root:

```bash
python -X utf8 docs/slides/make_figures.py      # slide charts → docs/slides/fig/
cd docs/slides && xelatex slides.tex && xelatex slides.tex
```

The beginner deck works the same way, from the repo root:

```bash
python -X utf8 docs/slides/beginner/make_figures.py      # its charts → docs/slides/beginner/img/
cd docs/slides/beginner && xelatex beginner_slides.tex && xelatex beginner_slides.tex
```

`tectonic slides.tex` works too (one command, no second run needed). Both decks use Windows fonts (Segoe UI,
Consolas, Leelawadee UI). LaTeX build files (`*.aux`, `*.log`, …) are git-ignored, so you can delete them.
