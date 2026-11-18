"""Source 3 — Traffy Fondue (BMA citizen complaint app) public feed.

Endpoint moved on 6 Nov 2026; the new one is a PostgREST RPC:
    https://api.traffy.in.th/postgrest/rpc/get_bkk_geojson_feed?start=YYYY-MM-DD&end=YYYY-MM-DD&limit=300&p_offset=N
It returns at most 300 rows per call, so we page one day at a time.

Run:  python -m scraping.traffy --start 2026-08-20 --end 2026-09-10
"""
from __future__ import annotations

import argparse
import time

import pandas as pd

from pipeline import config
from scraping.http import get_json

URL = "https://api.traffy.in.th/postgrest/rpc/get_bkk_geojson_feed"
PAGE = 300
KEEP = ["ticket_id", "timestamp", "type", "problem_type_fondue", "state", "state_type_latest", "district",
        "subdistrict", "description", "timestamp_finished", "duration_minutes_finished", "count_reopen", "star"]

# Complaint types we treat as "about the road" (Traffy's own Thai labels, checked against the
# 46k complaints of 11 Aug-14 Sep 2026): traffic violations, road, footpath, risky spot, taxi/bus,
# bridge. Signs, lighting and cleanliness are left out on purpose (not about traffic flow).
TRAFFIC_TYPES = {"ผิดกฎจราจร", "ถนน", "ทางเท้า", "จุดเสี่ยง", "แท็กซี่/รถเมล์", "สะพาน", "จราจร", "กีดขวาง"}
VIOLATION_TYPES = {"ผิดกฎจราจร"}  # illegal parking, riding on footpaths, ... (directly about congestion)
FLOOD_TYPES = {"น้ำท่วม", "ท่อระบายน้ำ"}
TYPE_EN = {"ผิดกฎจราจร": "traffic violation", "ถนน": "road", "ทางเท้า": "footpath", "จุดเสี่ยง": "risky spot",
           "แท็กซี่/รถเมล์": "taxi/bus", "สะพาน": "bridge", "น้ำท่วม": "flooding", "อื่นๆ": "other",
           "ไฟฟ้า": "electricity/lighting", "ความสะอาด": "cleanliness", "เสียง": "noise", "ต้นไม้": "trees",
           "ฝุ่นควัน&กลิ่น&PM2.5": "dust/smell/PM2.5", "หาบเร่แผงลอย": "street vendors", "ป้าย": "signs"}


def add_flags(df: pd.DataFrame) -> pd.DataFrame:
    types = df["problem_types"].fillna("").str.split("|").apply(set)
    df["is_traffic"] = types.apply(lambda t: bool(TRAFFIC_TYPES & t))
    df["is_violation"] = types.apply(lambda t: bool(VIOLATION_TYPES & t))
    df["is_flood"] = types.apply(lambda t: bool(FLOOD_TYPES & t))
    df["main_type_en"] = df["problem_types"].fillna("").str.split("|").str[0].map(TYPE_EN).fillna("other")
    return df


def fetch_day(day: str) -> list[dict]:
    """Page until a short page comes back. The response's `total` field undercounts (09-01: says
    1,213 but ~1,850 rows exist), so it is not used as the stop condition."""
    rows, offset, seen = [], 0, set()
    while True:
        # NB: the plain `offset` parameter answers `null` for any value > 0 (tested 18 Nov 2026);
        # the RPC's own `p_offset` parameter pages correctly. `limit` is capped at 300 server-side.
        js = get_json(URL, {"start": day, "end": day, "limit": PAGE, "p_offset": offset})
        feats = js.get("features", [])
        new = 0
        for f in feats:
            p = f["properties"]
            if p.get("ticket_id") in seen:
                continue
            seen.add(p.get("ticket_id"))
            new += 1
            lon, lat = f["geometry"]["coordinates"][:2]
            row = {k: p.get(k) for k in KEEP}
            row["lat"], row["lon"] = lat, lon
            rows.append(row)
        offset += PAGE
        if len(feats) < PAGE or new == 0 or offset > 20_000:
            return rows
        time.sleep(0.5)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates("ticket_id").copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["timestamp_finished"] = pd.to_datetime(df["timestamp_finished"], errors="coerce")
    df["problem_types"] = df["problem_type_fondue"].apply(lambda v: "|".join(v) if isinstance(v, list) else (v or ""))
    df = add_flags(df)
    df["hours_to_finish"] = df["duration_minutes_finished"] / 60
    df = df[(df.lat.between(13.4, 14.2)) & (df.lon.between(100.2, 101.0))]  # inside greater Bangkok
    return df.drop(columns=["problem_type_fondue", "duration_minutes_finished"])


def run(start: str, end: str) -> None:
    config.ensure_dirs()
    rows = []
    for day in pd.date_range(start, end, freq="D").strftime("%Y-%m-%d"):
        got = fetch_day(day)
        rows += got
        print(f"  {day}: {len(got)} complaints")
    df = clean(pd.DataFrame(rows))
    df.to_parquet(config.COMPLAINTS, index=False)
    print(f"complaints: {len(df):,} -> {config.COMPLAINTS}")


def reflag() -> None:
    """Recompute the category flags on the saved file (no re-download)."""
    df = add_flags(pd.read_parquet(config.COMPLAINTS))
    df.to_parquet(config.COMPLAINTS, index=False)
    print(f"reflagged {len(df):,}: traffic={df.is_traffic.mean():.1%}, violation={df.is_violation.mean():.1%}, "
          f"flood={df.is_flood.mean():.1%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--reflag", action="store_true", help="only recompute category flags on the saved file")
    args = ap.parse_args()
    if args.reflag:
        reflag()
    else:
        run(args.start, args.end)
