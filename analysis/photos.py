"""Load CCTV photos, and the fixed example picks used by notebooks and slides.

Teammates usually work from the data bundle, which carries only a sample of the 61,319 photos.
Everything that shows a photo goes through `read()`, so a missing file becomes a grey placeholder
instead of a crash. The example picks live here too, so the bundle builder ships exactly the
photos the notebooks and slides show (tools/make_data_bundle.py imports these functions).
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from pipeline import config

SIZE = (352, 288)  # the cameras' usual frame size


def exists(rel_path: str) -> bool:
    return (config.RAW / rel_path).is_file()


def placeholder(text: str = "photo not in this data bundle", size=SIZE) -> np.ndarray:
    """A grey RGB card with a short message, the same size as a camera frame."""
    w, h = size
    img = np.full((h, w, 3), 228, np.uint8)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), (170, 170, 170), 1)
    for i, line in enumerate(text.split("\n")):
        (tw, _), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.putText(img, line, ((w - tw) // 2, h // 2 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 90, 90), 1,
                    cv2.LINE_AA)
    return img


def read(rel_path: str, rgb: bool = True) -> np.ndarray:
    """Photo as an array (RGB by default). Missing or unreadable -> placeholder of the same kind."""
    path = config.RAW / rel_path
    img = None
    if path.is_file():
        img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        img = placeholder("photo not in this data bundle\nadd the course zip to data/raw/")
        return img if rgb else img[..., ::-1].copy()
    return img[..., ::-1].copy() if rgb else img


# ----------------------------------------------------------------------------- fixed example picks
def broken_examples(d: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    """Notebook 01: one photo per kind of broken frame, plus a normal one.
    `d` = catalog merged with quality (one row per image)."""
    return [("White offline page (blank)", d[d.is_blank].iloc[0]),
            ("Test card (off-size)", d[d.frame_size == "246x205"].iloc[0]),
            ("Cut-off JPEG (corrupt)", d[d.is_corrupt].iloc[0]),
            ("Normal frame", d[d.usable & (d.lighting == "day")].iloc[500])]


def slide_montage(f: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    """Slides: the six photos on the 'raw data is tiny and messy' slide. `f` = image_features."""
    return [
        ("Daytime traffic", f[(f.lighting == "day") & f.usable & (f.n_vehicles > 15)].iloc[100]),
        ("Rain at night", f[(f.lighting == "night") & (f.is_wet == True)].iloc[50]),  # noqa: E712
        ("Storm, lens wet", f[f.is_wet & (f.lighting == "day") & (f.p_wet > 0.85)].iloc[3]),
        ("Test card (offline)", f[f.is_off_size & (f.frame_size == "246x205")].iloc[0]),
        ("Cut-off JPEG", f[f.is_corrupt].iloc[0]),
        ("Camera clock says 1970", f[(f.camera_id == 212) & f.usable & (f.hour == 12)].iloc[0]),
    ]


# Demo frames named in docs/video/video_script.md (camera explorer during the live demo)
DEMO = {"camera_id": 26, "date": "2026-08-29"}
