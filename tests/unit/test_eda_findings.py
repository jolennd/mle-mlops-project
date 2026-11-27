"""Exploration on training rows only (R7): counts, ranges and missing rates as text.

No data rows, no plots and no absolute paths in the findings.
"""

import re

import pandas as pd
from test_notebook_thin import find_home_paths

from taxi_mlops import config
from taxi_mlops.eda import compute_findings, render_findings

CUTOFF = "2024-01-25 00:00"
EMBARGO = 60
MARKER = 3.14159  # an interior value: it is in a training row but is not a min or max


def _frame() -> pd.DataFrame:
    base = pd.Timestamp("2024-01-10 08:00")
    rows = []
    distances = [1.0, MARKER, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 2.2]
    for i, distance in enumerate(distances):
        pickup = base + pd.Timedelta(hours=i)
        rows.append(
            {
                "lpep_pickup_datetime": pickup,
                "lpep_dropoff_datetime": pickup + pd.Timedelta(minutes=10 + i),
                "PULocationID": 10 + i,
                "DOLocationID": 40 + i,
                "trip_distance": distance,
                "passenger_count": None if i < 2 else 1.0,
            }
        )
    # Training row removed by cleaning (duration 30 seconds).
    pickup = base + pd.Timedelta(hours=11)
    rows.append(
        {
            "lpep_pickup_datetime": pickup,
            "lpep_dropoff_datetime": pickup + pd.Timedelta(seconds=30),
            "PULocationID": 1,
            "DOLocationID": 2,
            "trip_distance": 1.0,
            "passenger_count": 1.0,
        }
    )
    # Inside the embargo (after 23:00 on 24 January) and after the cutoff: never used.
    for pickup, distance in [
        (pd.Timestamp("2024-01-24 23:30"), 77.7),
        (pd.Timestamp("2024-01-25 06:00"), 99.0),
        (pd.Timestamp("2024-01-30 06:00"), 98.0),
    ]:
        rows.append(
            {
                "lpep_pickup_datetime": pickup,
                "lpep_dropoff_datetime": pickup + pd.Timedelta(minutes=20),
                "PULocationID": 200,
                "DOLocationID": 201,
                "trip_distance": distance,
                "passenger_count": None,
            }
        )
    return pd.DataFrame(rows)


def _assert_clean_text(text: str) -> None:
    assert not re.search(r"(^|\s)(~|/)[\w.-]*/", text), "absolute or home path in text"
    assert not re.search(r"[A-Za-z]:\\", text), "Windows path in text"
    assert find_home_paths(text) == [], "home folder path in text"
    assert "![" not in text and ".png" not in text
    assert str(MARKER) not in text, "a data row value is in the text"


def test_findings_use_training_rows_only():
    findings = compute_findings(_frame(), cutoff=CUTOFF, embargo_minutes=EMBARGO)

    assert findings["training_rows"] == 11
    assert findings["rows_after_cleaning"] == 10
    assert findings["ranges"]["trip_distance"] == {"min": 1.0, "max": 5.0}
    last_pickup = pd.Timestamp(findings["ranges"]["lpep_pickup_datetime"]["max"])
    assert last_pickup < pd.Timestamp(CUTOFF) - pd.Timedelta(minutes=EMBARGO)
    assert findings["missing_rates"]["passenger_count"] == 2 / 11


def test_findings_contain_counts_ranges_and_missing_rates():
    findings = compute_findings(_frame(), cutoff=CUTOFF, embargo_minutes=EMBARGO)

    assert set(findings) >= {
        "training_rows",
        "rows_after_cleaning",
        "ranges",
        "missing_rates",
    }
    assert {"trip_distance", "lpep_pickup_datetime"} <= set(findings["ranges"])
    assert "passenger_count" in findings["missing_rates"]


def test_rendered_findings_are_text_without_rows_or_paths():
    findings = compute_findings(_frame(), cutoff=CUTOFF, embargo_minutes=EMBARGO)

    text = render_findings(findings)

    assert "training rows" in text.lower()
    assert "11" in text
    _assert_clean_text(text)


def test_committed_findings_are_clean_and_no_images_in_docs():
    path = config.REPO_ROOT / "docs" / "05-exploration-findings.md"
    assert path.is_file(), "findings file is missing"
    text = path.read_text()
    assert "training rows" in text.lower()
    _assert_clean_text(text)
    images = [
        p
        for p in (config.REPO_ROOT / "docs").rglob("*")
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".svg"}
    ]
    assert images == []
