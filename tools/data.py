"""Data bundle: build it, install it, check it.

The repo holds code only. The data bundle is one zip with every table the notebooks, dashboard and
slides read, plus a sample of the photos, so a teammate can run the project without the 1.6 GB
course zip or a GPU.

    python -m tools.data install <path-to-bundle.zip>   # teammates: unzip into the right place + check
    python -m tools.data check                          # what's on disk, is it intact, what can I run?
    python -m tools.data build                          # maintainer: make dist/bangkok-cctv-data-v<N>.zip

Why not Windows "Extract All": it puts the files one folder too deep (bundle-name/data/...), and the
code then finds nothing. `install` always extracts to the repo root and verifies every file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import config  # noqa: E402

BUNDLE_VERSION = 1
MANIFEST = config.DATA / "MANIFEST.json"
GUIDE_NAME = "BUNDLE_README.md"
DIST = ROOT / "dist"
SAMPLE_TIMES = ("08:00", "12:00", "17:30")   # per camera per day: morning rush, midday, evening rush

# What each part of the project reads (paths relative to the repo root)
NEEDS = {
    "Dashboard + notebooks 03-06 + slide charts": [
        "data/processed/image_features.parquet", "data/processed/camera_summary.parquet",
        "data/processed/camera_clusters.parquet", "data/processed/result_rain_effect.parquet",
        "data/processed/result_rain_event_study.parquet", "data/external/traffy_complaints.parquet",
        "data/external/weather_hourly.parquet", "data/external/osm_pois.parquet", "data/interim/boxes.parquet",
        "data/interim/ocr_clock_check.parquet", "data/labels/label_sample.csv", "data/labels/manual_counts.csv",
        "data/labels/wet_sample.csv", "data/labels/wet_manual.csv"],
    "Notebooks 01-02 (data audit, model accuracy)": [
        "data/interim/image_catalog.parquet", "data/interim/image_quality.parquet",
        "data/processed/cameras.parquet", "data/interim/boxes.parquet", "data/interim/ocr_clock_check.parquet"],
    "Rebuild the analysis tables (python -m pipeline.features)": [
        "data/interim/image_catalog.parquet", "data/interim/image_quality.parquet", "data/interim/detections.parquet",
        "data/interim/wetness.parquet", "data/processed/cameras.parquet", "data/processed/camera_pois.parquet",
        "data/external/weather_hourly.parquet", "data/external/air_quality_hourly.parquet",
        "data/external/traffy_complaints.parquet"],
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


# ------------------------------------------------------------------------------------------- build
def photo_sample() -> list[str]:
    """Photos to ship (paths relative to data/raw/): every photo a notebook, slide or label file shows,
    one photo per camera per day near 08:00 / 12:00 / 17:30, and the live-demo day of camera 26."""
    import pandas as pd

    from analysis import photos

    cat = pd.read_parquet(config.CATALOG)
    q = pd.read_parquet(config.QUALITY)
    feats = pd.read_parquet(config.FEATURES)
    d = cat.merge(q.drop(columns=["readable"]), on="image_id")
    keep: set[str] = set()
    for f in ("label_sample.csv", "wet_sample.csv"):
        keep |= set(pd.read_csv(config.LABELS / f).path)
    keep |= {r.path for _, r in photos.broken_examples(d)}
    keep |= {r.path for _, r in photos.slide_montage(feats)}
    demo = feats[(feats.camera_id == photos.DEMO["camera_id"]) & (feats.date == photos.DEMO["date"])]
    keep |= set(demo.path)
    usable = feats[feats.usable].copy()
    usable["minute"] = usable.timestamp.dt.hour * 60 + usable.timestamp.dt.minute
    for t in SAMPLE_TIMES:
        target = int(t[:2]) * 60 + int(t[3:])
        usable["gap"] = (usable.minute - target).abs()
        near = usable[usable.gap <= 20].sort_values("gap").groupby(["camera_id", "date"]).head(1)
        keep |= set(near.path)
    return sorted(keep)


def guide_text(n_photos: int, commit: str) -> str:
    return f"""# Bangkok CCTV data bundle v{BUNDLE_VERSION}

Built from commit `{commit}` on {datetime.now(timezone.utc):%Y-%m-%d}.

## Install (from the repo root, with the project's Python environment active)

    python -m tools.data install path/to/this-bundle.zip

Do not use Windows "Extract All" (it nests the files one folder too deep). `install` unzips to the
right place and checks every file. To check again later: `python -m tools.data check`.

## What's inside

* All tables the notebooks, dashboard and slide charts read (`data/processed`, `data/interim`, `data/external`)
* The course camera list `data/raw/cctv_info.csv`
* {n_photos:,} of the 61,319 photos: every photo a notebook, slide or label file shows, one photo per camera
  per day near 08:00 / 12:00 / 17:30, and every photo of camera 26 on Sat 29 Aug (the live-demo storm)

## What works with the bundle

Everything except re-running detection: all 6 notebooks, the dashboard (its camera explorer offers the
sampled photos), the slide charts, `python -m pipeline.features` and the unit tests.

Left out on purpose:
* `data/processed/cctv.duckdb` (a copy of the Parquet tables): rebuild in ~10 s with
  `python -m pipeline.features --duckdb-only`
* The other photos and the YOLO weights: only needed to re-run detection. Put the course
  `cctv_images.zip` in `data/raw/` and run `python -m pipeline.flow`.
"""


def build() -> Path:
    import pandas as pd  # noqa: F401  (fail early if the environment is wrong)

    files: list[Path] = []
    for folder in (config.PROCESSED, config.INTERIM, config.EXTERNAL):
        files += sorted(p for p in folder.glob("*.parquet"))
    files.append(config.CAMERA_INFO_CSV)
    sample = photo_sample()
    missing = [p for p in sample if not (config.RAW / p).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} sample photos are missing from data/raw/ — build needs the full photo set")
    files += [config.RAW / p for p in sample]

    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True).stdout.strip() or "unknown"
    entries = [{"path": p.relative_to(ROOT).as_posix(), "bytes": p.stat().st_size, "sha256": sha256(p)} for p in files]
    manifest = {
        "bundle_version": BUNDLE_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": commit,
        "photos_in_bundle": len(sample), "photos_total": 61319,
        "total_bytes": sum(e["bytes"] for e in entries),
        "files": entries,
    }
    DIST.mkdir(exist_ok=True)
    out = DIST / f"bangkok-cctv-data-v{BUNDLE_VERSION}.zip"
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in files:
            # parquet and jpg are already compressed: store them, deflating gains nothing and costs time
            z.write(p, p.relative_to(ROOT).as_posix(), compress_type=zipfile.ZIP_STORED)
        z.writestr("data/MANIFEST.json", json.dumps(manifest, indent=1))
        z.writestr(f"data/{GUIDE_NAME}", guide_text(len(sample), commit))
    print(f"built {out.relative_to(ROOT)}: {len(files):,} files ({len(sample):,} photos), "
          f"{human(out.stat().st_size)} zipped, data commit {commit}")
    return out


# ----------------------------------------------------------------------------------------- install
def install(zip_path: Path) -> int:
    zip_path = zip_path.expanduser().resolve()
    if not zip_path.is_file():
        print(f"✗ no such file: {zip_path}")
        return 1
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        if "data/MANIFEST.json" not in names:
            print("✗ this zip has no data/MANIFEST.json — is it the Bangkok CCTV data bundle?")
            return 1
        bad = [n for n in names if n.startswith("/") or ".." in Path(n).parts or not n.startswith("data/")]
        if bad:  # never write outside data/
            print(f"✗ refusing to extract: unexpected paths such as {bad[0]}")
            return 1
        print(f"extracting {len(names):,} files into {ROOT / 'data'} …")
        z.extractall(ROOT)
    return check()


# ------------------------------------------------------------------------------------------- check
def check(quick: bool = False) -> int:
    print(f"repo: {ROOT}")
    status = 0
    if MANIFEST.is_file():
        m = json.loads(MANIFEST.read_text(encoding="utf-8"))
        missing, corrupt = [], []
        for e in m["files"]:
            p = ROOT / e["path"]
            if not p.is_file():
                missing.append(e["path"])
            elif p.stat().st_size != e["bytes"] or (not quick and sha256(p) != e["sha256"]):
                corrupt.append(e["path"])
        ok = len(m["files"]) - len(missing) - len(corrupt)
        print(f"bundle v{m['bundle_version']} (data commit {m['git_commit']}, {m['created_utc'][:10]}): "
              f"{ok:,}/{len(m['files']):,} files intact" + (" (sizes only)" if quick else ""))
        for label, items in (("missing", missing), ("changed or corrupt", corrupt)):
            if items:
                status = 1
                print(f"  ✗ {len(items)} {label}, e.g. {items[0]}")
        if not missing and not corrupt:
            print("  ✓ every file matches its checksum")
    else:
        print("no data/MANIFEST.json: not installed from a bundle (fine if you ran the pipeline yourself)")

    print("\nwhat you can run:")
    for part, needs in NEEDS.items():
        gone = [n for n in needs if not (ROOT / n).is_file()]
        mark = "✓" if not gone else "✗"
        print(f"  {mark} {part}" + (f"  (missing {gone[0]}{' …' if len(gone) > 1 else ''})" if gone else ""))
        if gone and part.startswith("Dashboard"):
            status = 1
    n_photos = sum(1 for _ in config.IMAGES_DIR.glob("*/*.jpg")) if config.IMAGES_DIR.is_dir() else 0
    full = n_photos >= 61319 or config.IMAGES_ZIP.is_file()
    print(f"  {'✓' if full else '–'} Re-run detection from photos: {n_photos:,} of 61,319 photos on disk"
          + ("" if full else " (needs the course cctv_images.zip in data/raw/)"))
    if not config.DUCKDB.is_file():
        print("\nnote: no cctv.duckdb yet; build it with  python -m pipeline.features --duckdb-only  (only for SQL use)")
    print("\nresult:", "✓ ready" if status == 0 else "✗ fix the items above, or re-run install with the bundle zip")
    return status


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="make dist/bangkok-cctv-data-vN.zip (needs the full data)")
    p_inst = sub.add_parser("install", help="unzip a bundle into data/ and verify it")
    p_inst.add_argument("zip", type=Path)
    p_chk = sub.add_parser("check", help="verify data/ against the manifest and list what you can run")
    p_chk.add_argument("--quick", action="store_true", help="compare file sizes only, skip checksums")
    a = ap.parse_args()
    if a.cmd == "build":
        build()
    elif a.cmd == "install":
        sys.exit(install(a.zip))
    else:
        sys.exit(check(a.quick))


if __name__ == "__main__":
    main()
