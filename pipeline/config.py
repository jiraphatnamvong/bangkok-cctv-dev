"""Shared paths and settings. Every step imports from here so nothing hard-codes a path."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
EXTERNAL = DATA / "external"
LABELS = DATA / "labels"
FIGURES = ROOT / "docs" / "figures"

IMAGES_ZIP = RAW / "cctv_images.zip"
IMAGES_DIR = RAW / "cctv_images"
CAMERA_INFO_CSV = RAW / "cctv_info.csv"

# Output tables (one Parquet file per table, documented in docs/data_dictionary.md)
CAMERAS = PROCESSED / "cameras.parquet"
CATALOG = INTERIM / "image_catalog.parquet"
QUALITY = INTERIM / "image_quality.parquet"
DETECTIONS = INTERIM / "detections.parquet"            # one row per image (counts per class)
BOXES = INTERIM / "boxes.parquet"                      # one row per detected box
FEATURES = PROCESSED / "image_features.parquet"        # catalog + quality + counts + congestion
HOURLY = PROCESSED / "camera_hourly.parquet"           # camera x hour, joined with weather
WEATHER = EXTERNAL / "weather_hourly.parquet"
AIR = EXTERNAL / "air_quality_hourly.parquet"
POIS = EXTERNAL / "osm_pois.parquet"
CAMERA_POIS = PROCESSED / "camera_pois.parquet"
COMPLAINTS = EXTERNAL / "traffy_complaints.parquet"
CAMERA_COMPLAINTS = PROCESSED / "camera_complaints.parquet"
DUCKDB = PROCESSED / "cctv.duckdb"

# Bangkok local time. Every timestamp in every table is naive local time (Asia/Bangkok, UTC+7).
TZ = "Asia/Bangkok"

# Vision model
# yolo11x beat yolo11m on our 352x288 frames (more riders found); 640 beat 960/1280 (upscaling a
# tiny frame adds no detail and the model starts splitting cars into trucks). See notebook 02.
YOLO_WEIGHTS = str(ROOT / "models" / "yolo11x.pt")  # downloaded automatically on first run
YOLO_IMGSZ = 640
YOLO_CONF = 0.20                      # default box confidence for counting (notebook 02: 0.20 tracks hand counts
                                      # better than the usual 0.25 because most vehicles are small and blurry)
CLASS_CONF = {"person": 0.15}         # riders are small and blurry -> lower bar
# COCO has no "pickup" class, so YOLO labels Thailand's many pickups and vans as "truck". A truck box
# smaller than 2% of the frame is counted as a car; only bigger ones (real lorries) are heavy vehicles.
TRUCK_MIN_AREA = 0.02
# COCO class ids we keep -> our names
VEHICLE_CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
# Passenger-car equivalents (Thai DOH style weights) for a single congestion number per image
PCU = {"car": 1.0, "motorcycle": 0.33, "bus": 2.0, "truck": 2.0, "bicycle": 0.2}

# Wet-road threshold on CLIP p_wet (pipeline/wetness.py). Night scenes score higher overall (lights
# reflect even on dry roads), so the bar is higher. Checked on 36 blind hand labels (AUC 0.96).
WET_THRESHOLD = {"day": 0.50, "dark_day": 0.50, "twilight": 0.65, "night": 0.65}

# Spatial joins
POI_RADIUS_M = 500        # "around the camera" for OpenStreetMap places
COMPLAINT_RADIUS_M = 500  # Traffy Fondue complaints counted near a camera

SEED = 42


def ensure_dirs() -> None:
    for d in (RAW, INTERIM, PROCESSED, EXTERNAL, LABELS, FIGURES):
        d.mkdir(parents=True, exist_ok=True)
