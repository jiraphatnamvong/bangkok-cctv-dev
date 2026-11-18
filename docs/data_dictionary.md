# Data dictionary

All tables are Parquet files written by the pipeline (and copied into `data/processed/cctv.duckdb`).
Times are **naive Bangkok local time (UTC+7)** everywhere. Nothing under `data/` is committed to git;
run the pipeline to rebuild it (see the README).

## Raw (course data, `data/raw/`)

| File | What |
|---|---|
| `cctv_images/<camera_id>/<camera_id>_<location>_<direction>_<YYYYMMDD>_<HHMMSS>.jpg` | 61,319 JPEGs, 100 cameras, 25–31 Aug 2026, 06:00–21:00, ~every 10 min, mostly 352×288 |
| `cctv_info.csv` | one row per camera: Thai/English names, direction, latitude, longitude, image count |

## Step 1 · `processed/cameras.parquet` (100 rows)

| Column | Meaning |
|---|---|
| `camera_id` | BMA camera id (int) |
| `location`, `location_detail` | Thai name and direction |
| `name_en`, `direction_en` | English name/direction; Thai name when the CSV only has the placeholder "connect BMAcctv" |
| `latitude`, `longitude` | WGS84 |
| `image_count` | images per the course CSV |

The CSV's `ip_address` column is dropped (internal network address, not needed).

## Step 1 · `interim/image_catalog.parquet` (one row per image)

| Column | Meaning |
|---|---|
| `image_id` | `<camera_id>_<YYYYMMDD>_<HHMMSS>` — primary key used by every later table |
| `camera_id`, `timestamp` | parsed from the file name |
| `path` | path relative to `data/raw/` |
| `file_bytes`, `width`, `height`, `readable` | file size, frame size, whether the JPEG decodes |
| `md5`, `dup_md5` | file hash and exact-duplicate flag |
| `date`, `hour`, `dow`, `is_weekend`, `slot` | calendar helpers; `slot` = 10-minute bucket shared by all cameras |

## Step 2 · `interim/image_quality.parquet`

| Column | Meaning |
|---|---|
| `brightness`, `contrast` | mean and std of the grey image (0–255) |
| `sharpness` | variance of the Laplacian (low = blurry) |
| `saturation`, `glare_frac`, `dark_frac`, `green_frac` | mean saturation; share of near-white / near-black / flat-green pixels |
| `dhash`, `dhash_dist_prev` | 64-bit perceptual hash; Hamming distance to the previous frame of the camera |
| `is_blank`, `is_off_size`, `is_corrupt`, `is_frozen`, `is_placeholder` | quality flags (rules in `pipeline/quality.py`) |
| `frame_size` | `WxH` |
| `lighting` | `day` (06:30–18:15), `twilight`, `night` (≥19:00), `dark_day` |
| `usable` | passes every check → used in the analysis |

## Step 2b · `interim/ocr_clock_check.parquet` (~700 rows)

OCR of the clock printed on one noon frame per camera per day: `ocr_text`, `ocr_hhmmss`, `ocr_year`,
`ocr_month`, `drift_min` (camera clock − file-name time), `clock_status`.

## Step 3 · `interim/boxes.parquet` (one row per detected box, conf ≥ 0.10)

`image_id`, `cls` (person/bicycle/car/motorcycle/bus/truck), `conf`, `x1,y1,x2,y2` (pixels), `area_frac` (box area ÷ frame area).

## Step 3 · `interim/detections.parquet` (one row per image)

| Column | Meaning |
|---|---|
| `n_person`, `n_bicycle`, `n_car`, `n_motorcycle`, `n_bus`, `n_truck` | boxes above the threshold (0.25; persons 0.15) |
| `n_rider_only` | persons not on a detected bike → counted as one motorbike each (the model often sees the rider, not the bike) |
| `n_two_wheeler` | motorcycle + bicycle + rider_only |
| `n_heavy` | bus + truck |
| `n_vehicles` | car + two_wheeler + heavy |
| `pcu` | passenger-car units: car 1, two-wheeler 0.33, heavy 2 — one congestion number per frame |
| `vehicle_area_frac` | share of the frame covered by vehicle boxes (a density measure that favours near vehicles) |

## Step 3b · `interim/wetness.parquet` (one row per image)

`p_wet` — CLIP (ViT-B-16, LAION-2B) zero-shot probability that the road in the photo is wet (prompt ensemble,
wet vs dry). Blind check on 36 hand-labelled photos (`data/labels/wet_*.csv`): AUC 0.96.

## Step 4 · `processed/image_features.parquet` (one row per image)

Catalog + quality + detections + weather of that camera-hour + air quality, plus:

| Column | Meaning |
|---|---|
| `pcu_index` | `pcu` ÷ the camera's median `pcu` (1.0 = normal for this camera) |
| `pcu_z` | `pcu` standardised within the camera |
| `day_type` | weekday / weekend |
| `precipitation`, `rain_prev1h`, `rain_last3h` | mm in this hour, previous hour, last 3 hours (Open-Meteo, the camera's grid cell) |
| `is_rain`, `is_heavy_rain` | ≥ 0.5 mm/h, ≥ 4 mm/h |
| `temperature_2m`, `relative_humidity_2m`, `cloud_cover`, `weather_code` | Open-Meteo |
| `pm2_5`, `us_aqi` | Open-Meteo air quality (city centre) |
| `p_wet`, `is_wet` | wet-road score from step 3b; `is_wet` = `p_wet` ≥ 0.50 (day) / 0.65 (twilight, night) |

## Step 4 · `processed/camera_hourly.parquet`

Camera × date × hour means of the counts (`n_frames` usable frames in the hour) with the hour's weather.

## Step 4 · `processed/camera_summary.parquet` (one row per camera)

Daytime traffic profile (`mean_pcu`, `p90_pcu`, `share_two_wheeler`, `share_car`, `share_heavy`, `peak_hour`,
`peak_to_mean`, `usable_share`), nearby places (`n_<type>` within 500 m, `dist_<type>_m`, `road_class`,
`road_lanes_max`) and complaints (`complaints_*`, `median_hours_to_finish`). Notebook 04 adds `cluster`.

## Extra sources (`data/external/`)

| Table | Source | Rows | Join key |
|---|---|---|---|
| `weather_hourly.parquet` | Open-Meteo historical archive, 11 grid cells, 11 Aug–14 Sep 2026 | camera × hour | `camera_id`, `hour` |
| `air_quality_hourly.parquet` | Open-Meteo air-quality API (CAMS), city centre | hour | `hour` |
| `osm_pois.parquet` | OpenStreetMap Overpass: 11 place types around the cameras | one per place | distance to camera |
| `camera_pois.parquet` (processed) | counts within 500 m, nearest distance, road class from OSM | camera | `camera_id` |
| `traffy_complaints.parquet` | Traffy Fondue public feed, 11 Aug–14 Sep 2026 | one per complaint | distance + time |

Traffy columns: `ticket_id`, `timestamp`, `type`, `problem_types` (`|`-joined), `state`, `district`, `lat`, `lon`,
`timestamp_finished`, `hours_to_finish`, `main_type_en`, `is_traffic` (traffic violation, road, footpath, risky spot,
taxi/bus, bridge — 38 % of complaints), `is_violation` (traffic violation only — 14 %), `is_flood` (flooding — 2 %).
