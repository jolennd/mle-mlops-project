"""Fast checks on the golden baseline file. No real data needed."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "tests" / "golden" / "notebook_baseline.json"
DATA_SOURCES = ROOT / "docs" / "02-data-sources.md"
KEYS = {
    "data_file",
    "sha256",
    "split",
    "rows_raw",
    "rows_clean",
    "rows_train",
    "rows_valid",
    "rmse_model",
    "rmse_train_mean_baseline",
    "train_mean_duration",
}


@pytest.fixture(scope="module")
def golden():
    return json.loads(GOLDEN.read_text())


def test_golden_has_all_keys(golden):
    assert KEYS <= set(golden)


def test_golden_row_counts_consistent(golden):
    assert golden["rows_train"] + golden["rows_valid"] == golden["rows_clean"]
    assert golden["rows_clean"] <= golden["rows_raw"]


def test_golden_model_beats_mean_baseline(golden):
    assert golden["rmse_model"] < golden["rmse_train_mean_baseline"]


def test_golden_sha256_matches_data_sources_doc(golden):
    assert golden["sha256"] in DATA_SOURCES.read_text()
