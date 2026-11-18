"""Source 1 + 4 — Open-Meteo hourly weather and air quality (free, no API key).

Weather comes from the historical archive (ERA5/IFS reanalysis, ~9 km grid), so every camera gets
the grid cell it sits in. Air quality is the CAMS model (~11 km grid); one central point is enough.

Run:  python -m scraping.weather --start 2026-08-20 --end 2026-09-10
"""
from __future__ import annotations

import argparse

import pandas as pd

from pipeline import config
from scraping.http import get_json

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_VARS = ["precipitation", "rain", "temperature_2m", "relative_humidity_2m",
                "cloud_cover", "weather_code", "wind_speed_10m", "is_day"]
AIR_VARS = ["pm2_5", "pm10", "nitrogen_dioxide", "carbon_monoxide", "us_aqi"]
BANGKOK_CENTRE = (13.7563, 100.5018)


def _grid_cells(cams: pd.DataFrame, step: float = 0.05) -> pd.DataFrame:
    """Snap cameras to a ~5 km grid so we ask Open-Meteo once per cell, not once per camera."""
    cams = cams.copy()
    cams["cell_lat"] = (cams["latitude"] / step).round() * step
    cams["cell_lon"] = (cams["longitude"] / step).round() * step
    cams["cell_id"] = cams["cell_lat"].round(3).astype(str) + "_" + cams["cell_lon"].round(3).astype(str)
    return cams


def fetch_weather(cams: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    cams = _grid_cells(cams)
    cells = cams.drop_duplicates("cell_id")[["cell_id", "cell_lat", "cell_lon"]]
    frames = []
    for _, c in cells.iterrows():
        js = get_json(ARCHIVE_URL, {
            "latitude": c.cell_lat, "longitude": c.cell_lon, "start_date": start, "end_date": end,
            "hourly": ",".join(WEATHER_VARS), "timezone": config.TZ,
        })
        df = pd.DataFrame(js["hourly"]).rename(columns={"time": "hour"})
        df["cell_id"] = c.cell_id
        frames.append(df)
        print(f"  weather cell {c.cell_id}: {len(df)} hours")
    w = pd.concat(frames, ignore_index=True)
    w["hour"] = pd.to_datetime(w["hour"])
    # camera -> cell lookup, so later joins are simply (camera_id, hour)
    out = cams[["camera_id", "cell_id"]].merge(w, on="cell_id", how="left")
    return out


def fetch_air(start: str, end: str) -> pd.DataFrame:
    js = get_json(AIR_URL, {
        "latitude": BANGKOK_CENTRE[0], "longitude": BANGKOK_CENTRE[1], "start_date": start,
        "end_date": end, "hourly": ",".join(AIR_VARS), "timezone": config.TZ,
    })
    df = pd.DataFrame(js["hourly"]).rename(columns={"time": "hour"})
    df["hour"] = pd.to_datetime(df["hour"])
    return df


def run(start: str, end: str) -> None:
    config.ensure_dirs()
    cams = pd.read_parquet(config.CAMERAS)
    w = fetch_weather(cams, start, end)
    w.to_parquet(config.WEATHER, index=False)
    print(f"weather: {len(w):,} camera-hours -> {config.WEATHER}")
    a = fetch_air(start, end)
    a.to_parquet(config.AIR, index=False)
    print(f"air quality: {len(a):,} hours -> {config.AIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    args = ap.parse_args()
    run(args.start, args.end)
