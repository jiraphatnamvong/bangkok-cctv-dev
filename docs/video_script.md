# Video script — at most 15 minutes (confirmed by the TA)

Record with OBS or Zoom (screen + voice). One person per part; each part maps to slides in `docs/slides/slides.pdf`.
Numbers come from `docs/findings.md` — don't improvise new ones. Aim for **14:30** so you're never over.

| Time | Slides | Speaker | What to say (short) |
|---|---|---|---|
| 0:00–1:00 | 1–2 | Kongpob Saengkaew | Hook: "Bangkok is famous for traffic — but *what* makes it jam, and does anyone notice?" Our three parts: when (rain), where (places), and whether citizens notice (complaints). |
| 1:00–2:00 | 3 | Jiraphat Namvong | The raw data: 61,319 photos, 100 cameras, one week, tiny 352×288 frames, night, rain, offline cards. Time and camera are in the file name. |
| 2:00–3:00 | 4 | Phatthapol Saksermkiat | Our four extra sources and how each joins (time / place). One gotcha: Traffy's paging bug and how we found it. |
| 3:00–4:30 | 5 | Jiraphat Namvong | Walk the pipeline diagram left to right. Prefect runs it with one command. Quality: 99.1 % usable; the OCR check confirms the file-name time, and two cameras' own clocks are wrong (one says 1970). |
| 4:30–6:00 | 6 | Nontapat Intarasuksri | Detection: YOLO11x, riders counted as motorbikes, pickups vs trucks. Accuracy vs 39 hand counts (ρ = 0.86 cars). Counts are a lower bound → compare each camera with itself. |
| 6:00–6:45 | 7 | Nontapat Intarasuksri | The city's rhythm: weekday peaks 07:30 and 17:00; weekends start late. |
| 6:45–9:15 | 8–11 | Jiraphat Namvong + Phatthapol Saksermkiat | Rain: the 9 km weather model couldn't see the storms, so we made the cameras the rain gauge (CLIP, AUC 0.96). Wet road → motorbikes −37 %, cars −10 %; not a camera artefact (sharpness −4 %). They drop 17 % in the first 20 minutes and are back to normal after about an hour. |
| 9:15–10:45 | 12–14 | Kongpob Saengkaew | Places: three kinds of road. The obvious stories failed (schools, malls); places predict the *mix*: markets and bus stops → more motorbikes. Say why: arterial through-traffic. |
| 10:45–12:15 | 15–17 | Tanakrit Soontornwetchaphong + Khetsopon Krongyhut | Complaints: people complain in the rush hours (ρ = 0.56) — but where they complain follows malls and stations, not the fullest roads (ρ = 0.08). Footpath complaints near the arterials take 15 days vs 7. |
| 12:15–14:00 | 18 | Tanakrit Soontornwetchaphong | **Live demo** (screen-record the dashboard): switch the map to "Busier / quieter than normal", set Hours to 17–18 and Day type to Weekday → the map turns orange; open Rain tab; Camera explorer → camera 26, slide to the storm frame on Sat 29 Aug 16:15, show the boxes. |
| 14:00–14:30 | 19–20 | Kongpob Saengkaew | So what (one sentence from findings.md) + limits + next steps. |
| 14:30–14:45 | 21 | everyone | Thank you. |

## Demo checklist (do a dry run first)

* `streamlit run dashboard/app.py` already open in the browser, zoom 90 %, full screen.
* Pre-pick the camera for the explorer: camera 26 on Sat 29 Aug 16:15 (daylight, wet road with reflections,
  16 vehicles boxed). Avoid night frames: the model finds far fewer vehicles in the dark.
* Close notifications. Record at 1080p.

## After recording

1. Upload to YouTube as **Unlisted** (or Public).
2. Open the link in an **incognito window** — it must play without logging in.
3. Put the link in `docs/submission_checklist.md` and in the Drive folder's README.
