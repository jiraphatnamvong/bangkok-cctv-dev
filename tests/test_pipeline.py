"""Unit tests for the parts most likely to break silently. Run: python -m pytest -q"""
import numpy as np
import pandas as pd

from pipeline import config, detect, ingest, ocr_check
from scraping import osm, traffy


def test_file_name_parsing_handles_thai_and_underscores():
    m = ingest.NAME_RE.match("1028_แยกสะพานแดง_แยก_สะพาน_แดง_20260825_061012.jpg")
    assert m and m["camera_id"] == "1028" and m["date"] == "20260825" and m["time"] == "061012"


def test_ocr_parse_formats_seen_in_the_data():
    assert ocr_check.parse("28-08-2026 Fri 13:56:45")[0] == "13:56:45"
    assert ocr_check.parse("TF2-JJ-vp9-01 28-08-2026 Fri 12:06 48")[0] == "12:06:48"   # OCR lost a colon
    assert ocr_check.parse("Aug 25 2026 12:00:48")[1:] == (2026, 8)
    assert ocr_check.parse("06 Feb 1970 16:08:22")[1:] == (1970, 2)
    assert ocr_check.parse("12.65.50")[0] is None                                      # minute 65 is not a time


def _box(image_id, cls, x1, y1, x2, y2, conf=0.9, area=0.01):
    return dict(image_id=image_id, cls=cls, conf=conf, x1=x1, y1=y1, x2=x2, y2=y2, area_frac=area)


def test_rider_on_bike_is_not_double_counted_but_lone_rider_is():
    boxes = pd.DataFrame([
        _box("a", "motorcycle", 100, 100, 120, 130),
        _box("a", "person", 102, 85, 118, 115),   # sits on the bike
        _box("a", "person", 200, 100, 210, 130),  # rider whose bike was missed
        _box("a", "car", 10, 10, 60, 40, area=0.01),
    ])
    c = detect.counts_per_image(boxes, pd.Series(["a"])).iloc[0]
    assert c.n_two_wheeler == 2 and c.n_car == 1


def test_small_truck_counts_as_car_large_truck_as_heavy():
    boxes = pd.DataFrame([
        _box("b", "truck", 0, 0, 10, 10, area=config.TRUCK_MIN_AREA / 2),
        _box("b", "truck", 0, 0, 90, 90, area=config.TRUCK_MIN_AREA * 3),
    ])
    c = detect.counts_per_image(boxes, pd.Series(["b"])).iloc[0]
    assert c.n_car == 1 and c.n_heavy == 1


def test_low_confidence_boxes_are_ignored_and_empty_images_kept():
    boxes = pd.DataFrame([_box("c", "car", 0, 0, 5, 5, conf=0.05)])
    c = detect.counts_per_image(boxes, pd.Series(["c", "d"]))
    assert list(c.n_vehicles) == [0, 0]


def test_haversine_one_degree_latitude():
    assert abs(osm.haversine_m(13.0, 100.0, 14.0, 100.0) - 111_195) < 50


def test_traffy_flags():
    df = traffy.add_flags(pd.DataFrame({"problem_types": ["ผิดกฎจราจร|ถนน", "น้ำท่วม", "ความสะอาด", None]}))
    assert df.is_traffic.tolist() == [True, False, False, False]
    assert df.is_violation.tolist() == [True, False, False, False]
    assert df.is_flood.tolist() == [False, True, False, False]


def test_missing_photo_becomes_placeholder_not_crash():
    from analysis import photos
    img = photos.read("cctv_images/0/not_a_real_photo.jpg")
    assert img.shape == (288, 352, 3)


def test_bundle_install_refuses_paths_outside_data(tmp_path):
    import json
    import zipfile

    from tools import data
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("data/MANIFEST.json", json.dumps({"files": []}))
        z.writestr("data/../../escape.txt", "x")       # zip-slip attempt
    assert data.install(bad) == 1
    assert not (data.ROOT.parent / "escape.txt").exists()


def test_holm_is_monotone_and_capped():
    from analysis.topics import holm
    p = pd.Series([0.01, 0.04, 0.03, 0.5])
    adj = holm(p)
    assert (adj >= p).all() and adj.max() <= 1 and np.isclose(adj.iloc[0], 0.04)
