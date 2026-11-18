"""Step 3 — Computer vision: count road users in every image with a pretrained YOLO11 model.

Output
  boxes.parquet       one row per detected box (image_id, class, confidence, box, area share)
  detections.parquet  one row per image: counts per class, PCU (passenger-car units), box-area share

Runs on the GPU when available (RTX 4060: ~62k images in roughly 10-15 minutes).
Already-processed images are skipped, so the step can be stopped and resumed.

Options:
  --limit N        only the first N images (smoke test)
  --cameras a,b    only some cameras (how each teammate runs their own ~17 cameras)
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from pipeline import config

BATCH = 64
BOX_CONF_MIN = 0.10   # keep low-confidence boxes too, so the threshold can be tuned later without re-running


def _load_images(rel_paths):
    import cv2
    out = []
    for p in rel_paths:
        out.append(cv2.imdecode(np.fromfile(str(config.RAW / p), dtype=np.uint8), cv2.IMREAD_COLOR))
    return out


def detect(paths: pd.DataFrame, weights: str = config.YOLO_WEIGHTS, imgsz: int = config.YOLO_IMGSZ) -> pd.DataFrame:
    import torch                  # heavy, GPU-only: imported here so counting code works without it
    from ultralytics import YOLO

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(weights)
    rows = []
    ids, rels = paths["image_id"].tolist(), paths["path"].tolist()
    for i in range(0, len(ids), BATCH):
        b_ids, b_rel = ids[i:i + BATCH], rels[i:i + BATCH]
        imgs = _load_images(b_rel)
        results = model.predict(imgs, imgsz=imgsz, conf=BOX_CONF_MIN, classes=list(config.VEHICLE_CLASSES),
                                device=device, quantize=16 if device == 0 else None, verbose=False)
        for image_id, img, r in zip(b_ids, imgs, results):
            h, w = img.shape[:2]
            xyxy = r.boxes.xyxy.cpu().numpy()
            for (x1, y1, x2, y2), c, cf in zip(xyxy, r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()):
                rows.append((image_id, config.VEHICLE_CLASSES[c], float(cf), float(x1), float(y1), float(x2),
                             float(y2), float((x2 - x1) * (y2 - y1) / (w * h))))
        if (i // BATCH) % 50 == 0:
            print(f"  {min(i + BATCH, len(ids)):,}/{len(ids):,} images")
    return pd.DataFrame(rows, columns=["image_id", "cls", "conf", "x1", "y1", "x2", "y2", "area_frac"])


def _riders_without_bike(b: pd.DataFrame) -> pd.Series:
    """Persons not sitting on a detected motorcycle/bicycle, per image.

    At 352x288 the model rarely sees the motorbike itself but often sees its rider as a
    low-confidence 'person'. A person whose box centre lies over a detected two-wheeler is that
    bike's rider (already counted); every other person is counted as one extra two-wheeler.
    """
    persons = b[b.cls == "person"].reset_index(drop=True)
    persons["pid"] = persons.index
    bikes = b[b.cls.isin(["motorcycle", "bicycle"])]
    if persons.empty:
        return pd.Series(dtype=float)
    pairs = persons.merge(bikes, on="image_id", suffixes=("", "_b"))
    cx = (pairs.x1 + pairs.x2) / 2
    cy = (pairs.y1 + pairs.y2) / 2
    w = pairs.x2_b - pairs.x1_b
    h = pairs.y2_b - pairs.y1_b
    on_bike = (cx.between(pairs.x1_b - 0.3 * w, pairs.x2_b + 0.3 * w)
               & cy.between(pairs.y1_b - 1.2 * h, pairs.y2_b))
    matched = set(pairs.loc[on_bike, "pid"])
    free = persons[~persons.pid.isin(matched)]
    return free.groupby("image_id").size()


def counts_per_image(boxes: pd.DataFrame, image_ids: pd.Series) -> pd.DataFrame:
    thr = boxes["cls"].map(config.CLASS_CONF).fillna(config.YOLO_CONF)
    b = boxes[boxes.conf >= thr].copy()
    small_truck = (b.cls == "truck") & (b.area_frac < config.TRUCK_MIN_AREA)
    b.loc[small_truck, "cls"] = "car"  # pickups and vans (see config.TRUCK_MIN_AREA)
    counts = b.pivot_table(index="image_id", columns="cls", values="conf", aggfunc="size", fill_value=0)
    for c in config.VEHICLE_CLASSES.values():
        if c not in counts:
            counts[c] = 0
    counts = counts[list(config.VEHICLE_CLASSES.values())].add_prefix("n_")
    counts["n_rider_only"] = _riders_without_bike(b)
    veh = b[b.cls != "person"]
    counts["vehicle_area_frac"] = veh.groupby("image_id")["area_frac"].sum().clip(upper=1.0)
    counts = counts.reindex(image_ids, fill_value=0).fillna(0)
    counts.index.name = "image_id"
    counts["n_two_wheeler"] = counts["n_motorcycle"] + counts["n_bicycle"] + counts["n_rider_only"]
    counts["n_heavy"] = counts["n_bus"] + counts["n_truck"]
    counts["n_vehicles"] = counts["n_car"] + counts["n_two_wheeler"] + counts["n_heavy"]
    counts["pcu"] = (counts["n_car"] * config.PCU["car"] + counts["n_two_wheeler"] * config.PCU["motorcycle"]
                     + counts["n_heavy"] * config.PCU["bus"])
    int_cols = [c for c in counts if c.startswith("n_")]
    counts[int_cols] = counts[int_cols].astype(int)
    return counts.reset_index()


def run(limit: int | None = None, cameras: list[int] | None = None) -> None:
    cat = pd.read_parquet(config.CATALOG, columns=["image_id", "camera_id", "path", "readable"])
    todo = cat[cat.readable]
    if cameras:
        todo = todo[todo.camera_id.isin(cameras)]
    old = pd.read_parquet(config.BOXES) if config.BOXES.exists() else None
    done_ids = set(pd.read_parquet(config.DETECTIONS, columns=["image_id"]).image_id) if config.DETECTIONS.exists() else set()
    todo = todo[~todo.image_id.isin(done_ids)]
    if limit:
        todo = todo.head(limit)
    print(f"detect: {len(todo):,} images to process (already done: {len(done_ids):,})")
    if len(todo):
        new = detect(todo)
        boxes = pd.concat([old, new], ignore_index=True) if old is not None else new
        boxes.to_parquet(config.BOXES, index=False)
    else:
        boxes = old
    all_ids = pd.Series(sorted(done_ids | set(todo.image_id)))
    det = counts_per_image(boxes, all_ids)
    det.to_parquet(config.DETECTIONS, index=False)
    print(f"detections: {len(det):,} images, {len(boxes):,} boxes -> {config.DETECTIONS}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--cameras", type=lambda s: [int(x) for x in s.split(",")])
    a = ap.parse_args()
    run(a.limit, a.cameras)
