"""The same pipeline as pipeline/flow.py, as an Airflow DAG (for running inside the course's
Airflow Docker setup). Mount the repo at /opt/airflow/project and install requirements.txt.

Task graph:
    ingest >> quality >> detect >> wet_road ─┐
    ingest >> [weather, osm, traffy] ─┴─> features
"""
from __future__ import annotations

import sys
from datetime import datetime

from airflow import DAG
from airflow.operators.python import PythonOperator

sys.path.insert(0, "/opt/airflow/project")

from pipeline import detect, features, ingest, quality, wetness  # noqa: E402
from scraping import osm, traffy, weather  # noqa: E402

WINDOW = ("2026-08-11", "2026-09-14")

with DAG(
    dag_id="bangkok_cctv",
    start_date=datetime(2026, 11, 1),
    schedule=None,          # run on demand: the image set is a fixed snapshot
    catchup=False,
    default_args={"retries": 2},
    tags=["dsde", "cctv"],
) as dag:
    t_ingest = PythonOperator(task_id="ingest", python_callable=ingest.run)
    t_quality = PythonOperator(task_id="quality", python_callable=quality.run)
    t_detect = PythonOperator(task_id="detect", python_callable=detect.run)
    t_wet = PythonOperator(task_id="wet_road", python_callable=wetness.run)
    t_weather = PythonOperator(task_id="scrape_weather_air", python_callable=weather.run, op_args=WINDOW)
    t_osm = PythonOperator(task_id="scrape_osm", python_callable=osm.run)
    t_traffy = PythonOperator(task_id="scrape_traffy", python_callable=traffy.run, op_args=WINDOW)
    t_features = PythonOperator(task_id="features", python_callable=features.run)

    t_ingest >> t_quality >> t_detect >> t_wet >> t_features
    t_ingest >> [t_weather, t_osm, t_traffy] >> t_features
