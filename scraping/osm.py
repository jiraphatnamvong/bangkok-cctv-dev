"""Source 2 — OpenStreetMap via the Overpass API: what is around each camera.

Two things are collected:
  1. Places of interest (POIs) in the camera area, one query per place type (big queries time out).
  2. The class of the main road each camera looks at (motorway / trunk / primary / ...), one tiny
     query per camera. Road class is used to compare cameras fairly.

Run:  python -m scraping.osm
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from pipeline import config
from scraping.http import get_json

OVERPASS = ["https://overpass-api.de/api/interpreter"]  # the kumi mirror hung on every test (18 Nov 2026)

POI_TYPES = {
    "rail_station": 'nwr["railway"="station"]',
    "bus_stop": 'node["highway"="bus_stop"]',
    "school": 'nwr["amenity"="school"]',
    "university": 'nwr["amenity"~"^(university|college)$"]',
    "hospital": 'nwr["amenity"="hospital"]',
    "mall": 'nwr["shop"~"^(mall|department_store)$"]',
    "market": 'nwr["amenity"="marketplace"]',
    "temple": 'nwr["amenity"="place_of_worship"]',
    "fuel": 'nwr["amenity"="fuel"]',
    "office": 'nwr["office"]',
    "pier": 'nwr["amenity"="ferry_terminal"]',
}
ROAD_RANK = ["motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential"]


CACHE = config.EXTERNAL / "osm_cache"


def overpass(query: str) -> dict:
    """POST a query; answers are cached on disk by query hash, so a rerun after a 502 resumes."""
    import hashlib
    import json

    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / (hashlib.md5(query.encode()).hexdigest() + ".json")
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    last = None
    for round_ in range(4):  # the public server is often busy: back off for minutes, not seconds
        for url in OVERPASS:
            try:
                js = get_json(url, method="POST", data={"data": query}, tries=3, timeout=200)
                f.write_text(json.dumps(js), encoding="utf-8")
                return js
            except Exception as err:  # noqa: BLE001
                last = err
        print(f"  Overpass busy, waiting {60 * (round_ + 1)} s")
        time.sleep(60 * (round_ + 1))
    raise RuntimeError(f"Overpass failed: {last}")


def haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6_371_000 * 2 * np.arcsin(np.sqrt(a))


def _tiles(cams: pd.DataFrame, pad: float, step: float) -> list[tuple[float, float, float, float]]:
    """Cover the camera area with small boxes that hold at least one camera (the public server
    drops big-area queries, so we ask tile by tile)."""
    s0, w0 = cams.latitude.min() - pad, cams.longitude.min() - pad
    keys = {(int((la - s0) // step), int((lo - w0) // step)) for la, lo in zip(cams.latitude, cams.longitude)}
    # add neighbours so the 500 m ring around edge cameras is covered too
    keys |= {(i + di, j + dj) for i, j in keys for di in (-1, 0, 1) for dj in (-1, 0, 1)}
    return [(s0 + i * step, w0 + j * step, s0 + (i + 1) * step, w0 + (j + 1) * step) for i, j in sorted(keys)]


def fetch_pois(cams: pd.DataFrame, pad: float = 0.01, step: float = 0.04) -> pd.DataFrame:
    tiles = _tiles(cams, pad, step)
    print(f"  {len(tiles)} tiles x {len(POI_TYPES)} place types")
    rows = []
    for poi_type, selector in POI_TYPES.items():
        union = "".join(f"{selector}({s:.4f},{w:.4f},{n:.4f},{e:.4f});" for s, w, n, e in tiles)
        q = f"[out:json][timeout:180];({union});out center tags;"
        js = overpass(q)
        for el in js.get("elements", []):
            lat = el.get("lat", el.get("center", {}).get("lat"))
            lon = el.get("lon", el.get("center", {}).get("lon"))
            if lat is None:
                continue
            tags = el.get("tags", {})
            rows.append({"osm_id": f'{el["type"]}/{el["id"]}', "poi_type": poi_type, "lat": lat, "lon": lon,
                         "name": tags.get("name:en") or tags.get("name")})
        print(f"  {poi_type}: {sum(r['poi_type'] == poi_type for r in rows)}")
        time.sleep(2)  # be polite to the public server
    return pd.DataFrame(rows).drop_duplicates(["osm_id", "poi_type"])


def fetch_road_class(cams: pd.DataFrame, radius: int = 40) -> pd.DataFrame:
    rows = []
    for _, c in cams.iterrows():
        q = (f'[out:json][timeout:60];way(around:{radius},{c.latitude},{c.longitude})'
             f'["highway"~"^({"|".join(ROAD_RANK)})(_link)?$"];out tags;')
        js = overpass(q)
        found = [el["tags"].get("highway", "").replace("_link", "") for el in js.get("elements", [])]
        lanes = [el["tags"].get("lanes") for el in js.get("elements", []) if el["tags"].get("lanes")]
        best = min(found, key=ROAD_RANK.index) if found else "unknown"
        rows.append({"camera_id": c.camera_id, "road_class": best,
                     "road_lanes_max": max((int(x) for x in lanes if str(x).isdigit()), default=np.nan)})
        time.sleep(1)
    return pd.DataFrame(rows)


def camera_poi_features(cams: pd.DataFrame, pois: pd.DataFrame, radius: float) -> pd.DataFrame:
    """Per camera: number of each POI type within `radius` metres and distance to the nearest one."""
    out = cams[["camera_id"]].copy()
    for poi_type, g in pois.groupby("poi_type"):
        d = haversine_m(cams.latitude.values[:, None], cams.longitude.values[:, None],
                        g.lat.values[None, :], g.lon.values[None, :])
        out[f"n_{poi_type}"] = (d <= radius).sum(axis=1)
        out[f"dist_{poi_type}_m"] = d.min(axis=1).round(0)
    return out


def run() -> None:
    config.ensure_dirs()
    cams = pd.read_parquet(config.CAMERAS)
    pois = fetch_pois(cams)
    pois.to_parquet(config.POIS, index=False)
    print(f"POIs: {len(pois):,} -> {config.POIS}")
    roads = fetch_road_class(cams)
    feats = camera_poi_features(cams, pois, config.POI_RADIUS_M).merge(roads, on="camera_id")
    feats.to_parquet(config.CAMERA_POIS, index=False)
    print(f"camera POI features: {feats.shape} -> {config.CAMERA_POIS}")


if __name__ == "__main__":
    run()
