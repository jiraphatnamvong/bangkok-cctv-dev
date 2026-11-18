"""Step 2 — Image quality checks.

For every readable image we measure simple pixel statistics and turn them into flags:

  brightness   mean grey level (0-255)          -> dark / night frames
  contrast     std of grey level                -> blank or washed-out frames
  sharpness    variance of the Laplacian        -> blurry / rain-on-lens frames
  glare_frac   share of near-white pixels        -> headlight / sun glare
  dhash        64-bit perceptual hash            -> frozen feeds and placeholder ("no signal") images

Flags:
  is_placeholder  same exact file appears at 3+ different cameras (a "camera offline" card)
  is_frozen       identical to the previous frame of the same camera (the feed stopped updating)
  is_blank        almost no contrast
  is_off_size     frame size differs from the camera's usual size (offline / test-pattern card)
  is_corrupt      >= 5% flat pure-green pixels (a JPEG cut off mid-transfer)
  lighting        day / twilight / night from the capture time and brightness
  usable          readable, not a placeholder, not frozen, not blank  -> used for analysis
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd

from pipeline import config


def _stats(rel_path: str) -> dict:
    path = config.RAW / rel_path
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)  # handles Thai paths
    if img is None:
        return {"path": rel_path}
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    small = cv2.resize(grey, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    dhash = int("".join("1" if b else "0" for b in bits), 2)
    return {
        "path": rel_path,
        "brightness": float(grey.mean()),
        "contrast": float(grey.std()),
        "sharpness": float(cv2.Laplacian(grey, cv2.CV_64F).var()),
        "saturation": float(hsv[..., 1].mean()),
        "glare_frac": float((grey >= 245).mean()),
        "dark_frac": float((grey <= 20).mean()),
        # broken JPEG streams decode the missing part as flat pure green (0,135,0)
        "green_frac": float(((img[..., 1] >= 100) & (img[..., 2] <= 40) & (img[..., 0] <= 40)).mean()),
        "dhash": np.uint64(dhash).astype(np.int64).item(),  # stored signed so Parquet keeps it as int64
    }


def lighting(ts: pd.Series, brightness: pd.Series) -> pd.Series:
    """Bangkok, late August: sunrise ~06:05, sunset ~18:37 (civil dusk ~19:00)."""
    minutes = ts.dt.hour * 60 + ts.dt.minute
    out = np.where((minutes >= 6 * 60 + 30) & (minutes < 18 * 60 + 15), "day",
                   np.where((minutes >= 18 * 60 + 15) & (minutes < 19 * 60), "twilight",
                            np.where(minutes < 6 * 60 + 30, "twilight", "night")))
    out = pd.Series(out, index=ts.index)
    out[(out == "day") & (brightness < 45)] = "dark_day"  # very dark daytime frame (storm cloud / bad exposure)
    return out


def run() -> pd.DataFrame:
    cat = pd.read_parquet(config.CATALOG)
    paths = cat.loc[cat.readable, "path"].tolist()
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = list(pool.map(_stats, paths, chunksize=200))
    q = cat[["image_id", "camera_id", "timestamp", "path", "md5", "readable"]].merge(
        pd.DataFrame(rows), on="path", how="left")

    cams_per_md5 = q.groupby("md5")["camera_id"].transform("nunique")
    q["is_placeholder"] = cams_per_md5 >= 3
    q = q.sort_values(["camera_id", "timestamp"])
    q["is_frozen"] = (q["md5"] == q.groupby("camera_id")["md5"].shift()) & ~q["is_placeholder"]
    prev_hash = q.groupby("camera_id")["dhash"].shift()
    q["dhash_dist_prev"] = [
        bin((int(a) ^ int(b)) & 0xFFFFFFFFFFFFFFFF).count("1") if pd.notna(a) and pd.notna(b) else np.nan
        for a, b in zip(q["dhash"], prev_hash)
    ]
    q["is_blank"] = q["contrast"] < 8
    # Offline cards come in a different size from the camera's own frames
    # (white 400x266 error page, 246x205 colour-bar test pattern), so a size mismatch flags them.
    size = cat.set_index("image_id")[["width", "height"]].astype(str).agg("x".join, axis=1)
    q["frame_size"] = q["image_id"].map(size)
    modal = q.groupby("camera_id")["frame_size"].agg(lambda s: s.mode().iloc[0])
    q["is_off_size"] = q["frame_size"] != q["camera_id"].map(modal)
    q["is_corrupt"] = q["green_frac"] >= 0.05
    q["lighting"] = lighting(q["timestamp"], q["brightness"])
    q["usable"] = (q["readable"] & ~q["is_placeholder"] & ~q["is_frozen"] & ~q["is_blank"].fillna(True)
                   & ~q["is_off_size"] & ~q["is_corrupt"])
    q = q.drop(columns=["md5", "path", "timestamp", "camera_id"])
    q.to_parquet(config.QUALITY, index=False)
    print(f"quality: {len(q):,} rows, usable={int(q.usable.sum()):,}, placeholder={int(q.is_placeholder.sum())}, "
          f"frozen={int(q.is_frozen.sum())}, blank={int(q.is_blank.sum())}, "
          f"off-size={int(q.is_off_size.sum())}, corrupt={int(q.is_corrupt.sum())} -> {config.QUALITY}")
    return q


if __name__ == "__main__":
    run()
