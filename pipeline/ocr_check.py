"""Step 2b — Check the time in the file name against the clock printed on the image (OCR).

The pipeline takes capture time from the file name (the scraper's clock). Most frames also print the
camera's own clock. Reading it on a sample tells us whether the file-name time can be trusted and
how far each camera's clock is off.

Sample: one image per camera per day, taken at the top of the 12:00 hour (~700 images).
Output: data/interim/ocr_clock_check.parquet  (image_id, ocr_text, ocr_time, drift_min, clock_status)
"""
from __future__ import annotations

import re

import cv2
import numpy as np
import pandas as pd

from pipeline import config

OUT = config.INTERIM / "ocr_clock_check.parquet"
TIME_RE = re.compile(r"(?<!\d)(\d{1,2})\s?[:. ]\s?(\d{2})\s?[:. ]\s?(\d{2})(?!\d)")  # OCR often turns ':' into ' ' or '.'
YEAR_RE = re.compile(r"(19\d{2}|20\d{2})")
MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov",
                                      "dec"], start=1)}


def parse(text: str) -> tuple[str | None, int | None, int | None]:
    """Return (HH:MM:SS, year, month) found in the OCR text, any of them may be None."""
    hhmmss = None
    for t in TIME_RE.finditer(text):
        h, m, s = int(t[1]), int(t[2]), int(t[3])
        if h < 24 and m < 60 and s < 60 and not (1900 <= h * 100 + m <= 2100 and s < 13):  # skip "2026 08"-like hits
            hhmmss = f"{h:02d}:{m:02d}:{s:02d}"
            break
    y = YEAR_RE.search(text)
    year = int(y[1]) if y else None
    month = None
    low = text.lower()
    for name, num in MONTHS.items():
        if name in low:
            month = num
            break
    if month is None:  # numeric dates: 25-08-2026, 2026-08-25, 28/08/2026
        m = re.search(r"(\d{1,2})[-/.](\d{1,2})[-/.](20\d{2}|19\d{2})", text) or None
        if m:
            month = int(m[2])
        else:
            m = re.search(r"(20\d{2}|19\d{2})[-/.](\d{1,2})[-/.](\d{1,2})", text)
            month = int(m[2]) if m else None
    return hhmmss, year, month


def sample(cat: pd.DataFrame, q: pd.DataFrame) -> pd.DataFrame:
    d = cat.merge(q[["image_id", "usable"]], on="image_id")
    d = d[d.usable & (d.hour == 12)]
    return d.sort_values("timestamp").groupby(["camera_id", "date"]).head(1)


def run() -> pd.DataFrame:
    import easyocr  # heavy: only needed to read the photos, not to parse saved OCR text
    import torch

    cat = pd.read_parquet(config.CATALOG)
    q = pd.read_parquet(config.QUALITY)
    s = sample(cat, q)
    reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)
    rows = []
    for _, r in s.iterrows():
        img = cv2.imdecode(np.fromfile(str(config.RAW / r.path), dtype=np.uint8), cv2.IMREAD_COLOR)
        big = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        text = " ".join(reader.readtext(big, detail=0, allowlist="0123456789:-/. ADFJMNOSTWaceghilnoprstuvyb"))
        hhmmss, year, month = parse(text)
        rows.append({"image_id": r.image_id, "camera_id": r.camera_id, "file_time": r.timestamp,
                     "ocr_text": text, "ocr_hhmmss": hhmmss, "ocr_year": year, "ocr_month": month})
    o = classify(pd.DataFrame(rows))
    o.to_parquet(OUT, index=False)
    report(o)
    return o


def classify(o: pd.DataFrame) -> pd.DataFrame:
    parsed = o["ocr_text"].apply(parse)
    o["ocr_hhmmss"] = parsed.str[0]
    o["ocr_year"] = parsed.str[1]
    o["ocr_month"] = parsed.str[2]
    secs = pd.to_timedelta(o["ocr_hhmmss"], errors="coerce")
    ocr_t = o["file_time"].dt.normalize() + secs
    o["drift_min"] = (ocr_t - o["file_time"]).dt.total_seconds() / 60
    # Years like 2076 / 2028 / 2085 are OCR misreading "2026" on a tiny overlay, not a wrong clock.
    # Only a year before 2000 (e.g. 1970, a reset clock) counts as a wrong year. Checked by eye on
    # camera 212 ("06 Feb 1970") and camera 556 ("May 25 2026").
    o["clock_status"] = np.select(
        [o["ocr_year"].notna() & (o["ocr_year"] < 2000),
         o["ocr_month"].notna() & (o["ocr_month"] != 8),
         o["ocr_hhmmss"].isna(), o["drift_min"].abs() <= 15],
        ["wrong_year", "wrong_month", "no_clock_read", "ok_within_15min"], default="time_off_by_15min+")
    return o


def report(o: pd.DataFrame) -> None:
    ok = o.loc[o.clock_status == "ok_within_15min", "drift_min"]
    print(f"ocr check: {len(o)} images\n{o.clock_status.value_counts().to_string()}\n"
          f"median drift (ok rows) = {ok.median():+.1f} min, median |drift| = {ok.abs().median():.1f} min")


def reparse() -> None:
    """Re-run only the text parsing on the saved OCR output (no GPU)."""
    o = classify(pd.read_parquet(OUT))
    o.to_parquet(OUT, index=False)
    report(o)


if __name__ == "__main__":
    import sys
    reparse() if "--reparse" in sys.argv else run()
