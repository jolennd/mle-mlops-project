"""The sample request file at the repo root matches the request schema."""

import json
from pathlib import Path

import pytest

SAMPLE = Path(__file__).resolve().parents[2] / "sample-request.json"


def test_sample_request_matches_schema():
    from taxi_mlops.api.schemas import PredictRequest

    if not SAMPLE.is_file():
        pytest.fail("sample-request.json is missing at the repository root")
    body = json.loads(SAMPLE.read_text())

    parsed = PredictRequest.model_validate(body)

    assert 1 <= len(parsed.trips) <= 3
