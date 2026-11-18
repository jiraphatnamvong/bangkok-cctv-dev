"""Step 4 + 5 — Feature tables: join images, quality, detections and the 3 (+1) extra sources.

Outputs (all in data/processed/):
  image_features.parquet   one row per image: time, camera, quality flags, counts, congestion, weather
  camera_hourly.parquet    camera x date x hour averages, with weather and air quality
  camera_summary.parquet   one row per camera: traffic profile + nearby places + complaints
  camera_complaints.parquet  complaints within COMPLAINT_RADIUS_M of each camera, by type
  cctv.duckdb              every table above as a DuckDB table, for SQL and the dashboard
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from pipeline import config
from scraping.osm import haversine_m

IMAGE_WEEK = ("2026-08-25", "2026-09-01")  # [start, end) of the CCTV images


def _weather_features() -> pd.DataFrame:
    w = pd.read_parquet(config.WEATHER).sort_values(["camera_id", "hour"])
    g = w.groupby("camera_id")["precipitation"]
    w["rain_prev1h"] = g.shift(1)
    w["rain_last3h"] = g.transform(lambda s: s.rolling(3, min_periods=1).sum())
    w["is_rain"] = w["precipitation"] >= 0.5          # >= 0.5 mm in the hour = noticeable rain
    w["is_heavy_rain"] = w["precipitation"] >= 4.0    # >= 4 mm/h = heavy (TMD uses 10 mm/3h ~ 3.3 mm/h)
    return w[["camera_id", "hour", "precipitation", "rain_prev1h", "rain_last3h", "is_rain", "is_heavy_rain",
              "temperature_2m", "relative_humidity_2m", "cloud_cover", "weather_code"]]


def build_image_features() -> pd.DataFrame:
    cat = pd.read_parquet(config.CATALOG)
    q = pd.read_parquet(config.QUALITY)
    det = pd.read_parquet(config.DETECTIONS)
    df = cat.merge(q.drop(columns=["readable"]), on="image_id").merge(det, on="image_id", how="left")
    df["hour_ts"] = df["timestamp"].dt.floor("h")
    df = df.merge(_weather_features().rename(columns={"hour": "hour_ts"}), on=["camera_id", "hour_ts"], how="left")
    air = pd.read_parquet(config.AIR).rename(columns={"hour": "hour_ts"})[["hour_ts", "pm2_5", "us_aqi"]]
    df = df.merge(air, on="hour_ts", how="left")
    wet_path = config.INTERIM / "wetness.parquet"
    if wet_path.exists():  # step 3b: wet road seen in the photo itself
        df = df.merge(pd.read_parquet(wet_path), on="image_id", how="left")
        df["is_wet"] = df["p_wet"] >= df["lighting"].map(config.WET_THRESHOLD)

    # Congestion relative to each camera's own normal level (cameras see very different road areas)
    u = df[df.usable]
    base = u.groupby("camera_id")["pcu"].median().clip(lower=0.5)
    df["pcu_index"] = df["pcu"] / df["camera_id"].map(base)
    mu, sd = u.groupby("camera_id")["pcu"].mean(), u.groupby("camera_id")["pcu"].std().replace(0, np.nan)
    df["pcu_z"] = (df["pcu"] - df["camera_id"].map(mu)) / df["camera_id"].map(sd)
    df["day_type"] = np.where(df["is_weekend"], "weekend", "weekday")
    df["minute_of_day"] = df["timestamp"].dt.hour * 60 + df["timestamp"].dt.minute
    keep = [c for c in df.columns if c not in ("folder_camera_id", "md5", "name_parsed", "dhash")]
    df = df[keep]
    df.to_parquet(config.FEATURES, index=False)
    print(f"image_features: {df.shape} -> {config.FEATURES}")
    return df


def build_camera_hourly(img: pd.DataFrame) -> pd.DataFrame:
    u = img[img.usable]
    agg = u.groupby(["camera_id", "date", "hour", "hour_ts", "day_type"], as_index=False).agg(
        n_frames=("image_id", "size"), n_car=("n_car", "mean"), n_two_wheeler=("n_two_wheeler", "mean"),
        n_heavy=("n_heavy", "mean"), n_vehicles=("n_vehicles", "mean"), pcu=("pcu", "mean"),
        pcu_index=("pcu_index", "mean"), pcu_z=("pcu_z", "mean"), vehicle_area_frac=("vehicle_area_frac", "mean"),
        brightness=("brightness", "mean"), precipitation=("precipitation", "first"),
        rain_last3h=("rain_last3h", "first"), is_rain=("is_rain", "first"), pm2_5=("pm2_5", "first"))
    agg.to_parquet(config.HOURLY, index=False)
    print(f"camera_hourly: {agg.shape} -> {config.HOURLY}")
    return agg


def build_camera_complaints(cams: pd.DataFrame) -> pd.DataFrame:
    c = pd.read_parquet(config.COMPLAINTS)
    d = haversine_m(cams.latitude.values[:, None], cams.longitude.values[:, None],
                    c.lat.values[None, :], c.lon.values[None, :])
    near = d <= config.COMPLAINT_RADIUS_M
    week = c.timestamp.between(*IMAGE_WEEK, inclusive="left").values
    out = cams[["camera_id"]].copy()
    out["complaints_all"] = near.sum(1)
    out["complaints_traffic"] = (near & c.is_traffic.values).sum(1)
    out["complaints_violation"] = (near & c.is_violation.values).sum(1)
    out["complaints_flood"] = (near & c.is_flood.values).sum(1)
    out["complaints_week"] = (near & week).sum(1)
    out["complaints_traffic_week"] = (near & week & c.is_traffic.values).sum(1)
    hrs = np.where(near, c.hours_to_finish.values[None, :], np.nan)
    with np.errstate(all="ignore"):
        out["median_hours_to_finish"] = np.nanmedian(np.where(np.isfinite(hrs), hrs, np.nan), axis=1)
    days = (c.timestamp.max() - c.timestamp.min()).days + 1
    out["complaint_window_days"] = days
    out.to_parquet(config.CAMERA_COMPLAINTS, index=False)
    print(f"camera_complaints: {out.shape} -> {config.CAMERA_COMPLAINTS}")
    return out


def build_camera_summary(img: pd.DataFrame, cams: pd.DataFrame, comp: pd.DataFrame) -> pd.DataFrame:
    u = img[img.usable & (img.lighting == "day")]
    prof = u.groupby("camera_id").agg(
        frames=("image_id", "size"), mean_pcu=("pcu", "mean"), mean_vehicles=("n_vehicles", "mean"),
        p90_pcu=("pcu", lambda s: s.quantile(0.9)), mean_area=("vehicle_area_frac", "mean"),
        share_two_wheeler=("n_two_wheeler", "sum"), share_car=("n_car", "sum"), share_heavy=("n_heavy", "sum"))
    tot = prof[["share_two_wheeler", "share_car", "share_heavy"]].sum(axis=1).replace(0, np.nan)
    for c in ("share_two_wheeler", "share_car", "share_heavy"):
        prof[c] = prof[c] / tot
    hourly = u.groupby(["camera_id", "hour"])["pcu"].mean().unstack()
    prof["peak_hour"] = hourly.idxmax(axis=1)
    prof["peak_to_mean"] = hourly.max(axis=1) / hourly.mean(axis=1)
    usable_share = img.groupby("camera_id")["usable"].mean().rename("usable_share")
    summ = (cams.merge(prof.reset_index(), on="camera_id", how="left").merge(usable_share.reset_index(), on="camera_id")
            .merge(comp, on="camera_id", how="left"))
    if config.CAMERA_POIS.exists():
        summ = summ.merge(pd.read_parquet(config.CAMERA_POIS), on="camera_id", how="left")
    summ.to_parquet(config.PROCESSED / "camera_summary.parquet", index=False)
    print(f"camera_summary: {summ.shape}")
    return summ


def to_duckdb() -> None:
    tables = {
        "cameras": config.CAMERAS, "image_features": config.FEATURES, "camera_hourly": config.HOURLY,
        "camera_summary": config.PROCESSED / "camera_summary.parquet", "camera_complaints": config.CAMERA_COMPLAINTS,
        "camera_pois": config.CAMERA_POIS, "weather_hourly": config.WEATHER, "air_quality_hourly": config.AIR,
        "osm_pois": config.POIS, "traffy_complaints": config.COMPLAINTS, "boxes": config.BOXES,
    }
    con = duckdb.connect(str(config.DUCKDB))
    for name, path in tables.items():
        if path.exists():
            con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM read_parquet('{path.as_posix()}')")
    con.close()
    print(f"duckdb: {len(tables)} tables -> {config.DUCKDB}")


def run() -> None:
    config.ensure_dirs()
    cams = pd.read_parquet(config.CAMERAS)
    img = build_image_features()
    build_camera_hourly(img)
    comp = build_camera_complaints(cams)
    build_camera_summary(img, cams, comp)
    to_duckdb()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--duckdb-only", action="store_true",
                    help="only (re)build data/processed/cctv.duckdb from the Parquet tables (~10 s); "
                         "the data bundle leaves the .duckdb file out because it duplicates them")
    if ap.parse_args().duckdb_only:
        config.ensure_dirs()
        to_duckdb()
    else:
        run()
