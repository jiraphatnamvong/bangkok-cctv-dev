"""End-to-end pipeline, orchestrated with Prefect.

    raw zip ─► [1] ingest ─► [2] quality ─► [3] detect ─► [3b] wet road ─┐
                                                                        ├─► [4] features + join ─► DuckDB ─► dashboard
    APIs ───► weather · air · OSM · Traffy ─────────────────────────────┘

Run everything:            python -m pipeline.flow
Skip the slow GPU steps:   python -m pipeline.flow --skip-detect   (reuses detections and wet-road scores)
Add the OCR clock check:   python -m pipeline.flow --with-ocr
Skip re-scraping:          python -m pipeline.flow --skip-scrape

Why Prefect and not Airflow: it runs as plain Python on Windows (Airflow needs Docker/WSL there),
yet gives the same things we use Airflow for in class: tasks, dependencies, retries, logs, a UI
(`prefect server start`). The same task graph is mirrored as an Airflow DAG in airflow/dags/.
"""
from __future__ import annotations

import argparse

from prefect import flow, task

from pipeline import config, detect, features, ingest, ocr_check, quality, wetness
from scraping import osm, traffy, weather

SOURCE_WINDOW = ("2026-08-11", "2026-09-14")  # image week (25-31 Aug) plus two weeks either side


@task(name="1-ingest")
def t_ingest():
    ingest.run()


@task(name="2-quality")
def t_quality():
    quality.run()


@task(name="3-detect")
def t_detect():
    detect.run()


@task(name="3b-wet-road")
def t_wetness():
    wetness.run()


@task(name="2b-ocr-clock-check")
def t_ocr():
    ocr_check.run()


@task(name="scrape-weather+air", retries=2, retry_delay_seconds=60)
def t_weather():
    weather.run(*SOURCE_WINDOW)


@task(name="scrape-osm", retries=2, retry_delay_seconds=120)
def t_osm():
    osm.run()


@task(name="scrape-traffy", retries=2, retry_delay_seconds=60)
def t_traffy():
    traffy.run(*SOURCE_WINDOW)


@task(name="4-features+duckdb")
def t_features():
    features.run()


@flow(name="bangkok-cctv", log_prints=True)
def cctv_flow(skip_detect: bool = False, skip_scrape: bool = False, with_ocr: bool = False):
    config.ensure_dirs()
    i = t_ingest.submit()
    q = t_quality.submit(wait_for=[i])
    gpu = []  # GPU steps run one after another so they don't fight over 8 GB of VRAM
    if not skip_detect:
        d = t_detect.submit(wait_for=[q])
        w = t_wetness.submit(wait_for=[d])
        gpu = [d, w]
        if with_ocr:
            gpu.append(t_ocr.submit(wait_for=[w]))
    scrapes = [] if skip_scrape else [t_weather.submit(wait_for=[i]), t_osm.submit(wait_for=[i]),
                                      t_traffy.submit(wait_for=[i])]
    t_features.submit(wait_for=[q] + gpu + scrapes).result()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-detect", action="store_true")
    ap.add_argument("--skip-scrape", action="store_true")
    ap.add_argument("--with-ocr", action="store_true", help="also run the OCR clock check (~5 min, GPU)")
    a = ap.parse_args()
    cctv_flow(skip_detect=a.skip_detect, skip_scrape=a.skip_scrape, with_ocr=a.with_ocr)
