"""Step 1 — Ingest & catalogue.

* Unzips the course archive (once).
* Cleans the camera list (cctv_info.csv) into cameras.parquet.
* Builds image_catalog.parquet: one row per image with camera, capture time, path, size and MD5.

Capture time and camera id come from the file name:
    <camera_id>_<location>_<detail>_<YYYYMMDD>_<HHMMSS>.jpg
The location parts can themselves contain '_' or '-', so the regex anchors on the two ends.
"""
from __future__ import annotations

import hashlib
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from PIL import Image

from pipeline import config

NAME_RE = re.compile(r"^(?P<camera_id>\d+)_(?P<label>.*)_(?P<date>\d{8})_(?P<time>\d{6})\.jpg$", re.IGNORECASE)


def unzip() -> None:
    if config.IMAGES_DIR.exists() and any(config.IMAGES_DIR.iterdir()):
        print("images already unzipped")
        return
    with zipfile.ZipFile(config.IMAGES_ZIP) as z:
        z.extractall(config.RAW)
    print(f"unzipped -> {config.IMAGES_DIR}")


def clean_cameras() -> pd.DataFrame:
    cams = pd.read_csv(config.CAMERA_INFO_CSV, encoding="utf-8")
    for col in ("location", "location_detail", "location_en", "location_detail_en"):
        cams[col] = cams[col].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    # 'connect BMAcctv' is a placeholder, not a real English name -> fall back to the Thai name
    placeholder = cams["location_en"].str.lower().str.contains("connect bmacctv")
    cams["name_en"] = cams["location_en"].where(~placeholder, cams["location"])
    cams["direction_en"] = cams["location_detail_en"].where(~placeholder, cams["location_detail"])
    cams["camera_id"] = cams["camera_id"].astype(int)
    cams = cams.drop(columns=["ip_address"])  # internal network address, not useful and not ours to publish
    cams.to_parquet(config.CAMERAS, index=False)
    print(f"cameras: {len(cams)} -> {config.CAMERAS}")
    return cams


def _file_row(path) -> dict:
    m = NAME_RE.match(path.name)
    row = {"path": str(path.relative_to(config.RAW)).replace("\\", "/"), "file_bytes": path.stat().st_size,
           "folder_camera_id": int(path.parent.name)}
    if m:
        row["camera_id"] = int(m["camera_id"])
        row["timestamp"] = pd.Timestamp(f'{m["date"]} {m["time"]}')
    data = path.read_bytes()
    row["md5"] = hashlib.md5(data).hexdigest()
    try:
        with Image.open(path) as im:
            row["width"], row["height"] = im.size
            im.verify()
        row["readable"] = True
    except Exception:  # noqa: BLE001 - any decode failure means the file is broken
        row["readable"] = False
    return row


def build_catalog() -> pd.DataFrame:
    files = sorted(config.IMAGES_DIR.glob("*/*.jpg"))
    with ThreadPoolExecutor(max_workers=16) as pool:
        rows = list(pool.map(_file_row, files, chunksize=256))
    cat = pd.DataFrame(rows)
    cat["name_parsed"] = cat["timestamp"].notna()
    cat["camera_id"] = cat["camera_id"].fillna(cat["folder_camera_id"]).astype(int)
    cat = cat.sort_values(["camera_id", "timestamp"]).reset_index(drop=True)
    cat["image_id"] = cat["camera_id"].astype(str) + "_" + cat["timestamp"].dt.strftime("%Y%m%d_%H%M%S")
    cat["date"] = cat["timestamp"].dt.date.astype(str)
    cat["hour"] = cat["timestamp"].dt.hour
    cat["dow"] = cat["timestamp"].dt.day_name()
    cat["is_weekend"] = cat["timestamp"].dt.day_of_week >= 5
    # 10-minute slot shared by all cameras, so frames from different cameras line up
    cat["slot"] = cat["timestamp"].dt.floor("10min")
    cat["dup_md5"] = cat.duplicated("md5", keep="first")
    cat.to_parquet(config.CATALOG, index=False)
    print(f"catalog: {len(cat):,} images, {cat.camera_id.nunique()} cameras, "
          f"{cat.timestamp.min()} -> {cat.timestamp.max()}, unreadable={int((~cat.readable).sum())}, "
          f"exact duplicates={int(cat.dup_md5.sum())} -> {config.CATALOG}")
    return cat


def run() -> None:
    config.ensure_dirs()
    unzip()
    clean_cameras()
    build_catalog()


if __name__ == "__main__":
    run()
