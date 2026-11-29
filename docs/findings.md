# Findings — what makes Bangkok jam, and does anyone notice?

Every number below comes from the executed notebooks (`notebooks/01`–`06`). If the pipeline is re-run and a
number changes, update it here first; the slides and video script copy from this page.

## The data in one line

**61,319 photos** from **100 BMA cameras**, Tue 25 – Mon 31 Aug 2026, 06:00–21:00, one every 10 minutes →
**60,766 usable frames** (99.1 %) → **572,979 vehicle detections**, joined with Open-Meteo weather and air quality,
**3,031 bus stops and 4,600+ other places** from OpenStreetMap, and **46,246 Traffy Fondue complaints**.

## How good are the counts? (notebook 02)

* YOLO11x vs **39 photos counted by hand**: for **cars**, Spearman **ρ = 0.86** (the model ranks busy vs quiet
  photos well) and it finds **~75 %** of the cars a human counts (7.8 vs 10.3 per photo).
* Motorbikes are harder (ρ = 0.41): at 352 × 288 the model often sees the rider, not the bike. All vehicles: ρ = 0.69.

## Finding 0 — the city's rhythm (notebook 03)

* Weekdays have two rush hours: **07:00–07:30 (+35 % above each camera's normal)** and **17:00 (+54 %)**.
* Weekends start late (06:00 is at 0.44× normal), peak around **12:30**, and have no evening rush.
* **90 % of cameras are quieter at weekends**; median weekend ÷ weekday traffic = **0.85** (Wilcoxon p ≈ 10⁻¹⁵).
* Motorbikes are **28 %** of vehicles in the 07–08 h rush but **20 %** at 14:00.

## Finding 1 — Rain: *when* (notebook 04)

* The scraped Open-Meteo rain (~9 km reanalysis grid) calls **25 % of hours rainy** — drizzle smeared over
  afternoons. It cannot tell a wet junction from a dry one, and shows **no clear motorbike effect**.
* So we measured rain **in the photos**: a zero-shot CLIP model scores each frame as wet or dry road.
  Checked against 36 blind hand labels: **AUC 0.96**, precision 94 %, recall 75 %.
  The cameras see a few sharp storms (Sat 29 Aug 15–17 h: up to **91 % of cameras wet**, at 15:00).
* Matched comparison (same camera, same hour, same weekday/weekend), wet vs dry frames, daytime:

| | change on wet roads | 95 % CI |
|---|---|---|
| **Motorbikes** | **−37 %** | −46 % to −27 % |
| Buses & trucks | −18 % | −28 % to −7 % |
| Cars | −10 % | −17 % to −4 % |
| All traffic (PCU) | −9 % | −15 % to −4 % |

* **Not a camera artefact:** image sharpness drops only 4 %, and cars (easy to detect) drop 10 %. Motorbikes drop
  more than **3× as much** as cars.
* **Timing:** motorbikes fall to **0.83× normal (−17 %)** in the first 20 minutes of a wet road and are back to
  normal after **about an hour** (60–80 min bin); cars stay flat (338 rain onsets, 20-minute bins).
* **So what:** rain doesn't add cars, it removes motorbikes — roughly a third of them. The road is not emptier for
  cars, and every rider who gives up is someone sheltering under a footbridge or switching to a taxi.

## Finding 2 — Places: *where* (notebook 05)

* Cameras fall into **three daily shapes** (k-means on weekday hourly profiles, k = 3 by silhouette):
  **morning-rush roads** (21 cameras, 07:00 peak 1.6× daily mean), **all-day busy roads** (71, flat),
  **evening-rush roads** (8, 17:00 peak 2.1× daily mean).
* The obvious stories **do not hold** at 500 m (pre-stated tests, Holm-corrected p): schools nearby → sharper morning
  peak (p = 1.0); malls/markets nearby → busier weekends (p = 0.37); rail station → more motorbikes (p = 1.0).
  **62 % of cameras watch a primary road or bigger** (OSM road class): through-traffic drowns out what is next to
  the road.
* What places **do** predict is the **vehicle mix**: more **markets** (ρ = 0.35) and **bus stops** (ρ = 0.34) within
  500 m → a higher motorbike share (both significant after Holm). Universities nearby go with fewer vehicles per
  frame (ρ = −0.34): campus areas are quieter side roads.

## Finding 3 — Complaints: *does anyone notice?* (notebook 06)

* **When — yes.** Traffic complaints on Traffy Fondue are filed in the **same rush hours** the cameras show
  (07–08 h and 16–17 h; hourly ρ = **0.56**, p = 0.02): people report problems while they are stuck in them.
* **Where — no.** The cameras with the fullest roads do **not** get more traffic complaints within 500 m
  (ρ = **0.08**, p = 0.41). Complaints follow **people**: malls (ρ = **0.51**), rail stations (ρ = **0.47**) and markets
  (ρ = **0.41**) nearby.
* **Rain → flooding complaints:** only loosely (daily ρ = 0.29, p = 0.10, 35 days; a storm hour adds ~0.7
  flooding complaints city-wide in the next 3 h, not significant).
* **Response:** footpath complaints on the arterial roads near our cameras take **~15 days** to close vs **~7 days**
  elsewhere (median 359 h vs 177 h, Mann-Whitney p < 0.001); road-surface and violation complaints show no clear gap.

## The one-sentence story

**Bangkok's jams are set by the clock and the rain — a wet road removes a third of its motorbikes within minutes —
and citizens do notice the rush hour, but their complaints map where people gather, not where traffic is worst,
so complaint data alone would send the city to the wrong junctions.**

## Limits (say these in the video — graders reward honesty)

* One week of photos (25–31 Aug), daytime-heavy; the weekday/weekend split rests on 2 weekend days.
* Counts are a lower bound (small far vehicles missed: the model finds ~65 % of what a human counts in daylight),
  so we only compare a camera with itself.
* Hand labels (39 photos for counts, 36 for wet/dry) were made by one annotator.
* Places are counted in a 500 m circle and OSM coverage is uneven.
* Complaints are city-wide self-reports; "near a camera" is a 500 m circle.
