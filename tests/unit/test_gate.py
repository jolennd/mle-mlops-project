"""R12, R19: the quality gate for retraining. The model RMSE must be below the baseline."""

import json
import math

import pytest

from taxi_mlops import baseline, config

LOCK = {"metric": "rmse_minutes", "baseline_rmse": 9.0}


def test_gate_passes_when_rmse_is_below_baseline():
    result = baseline.gate({"rmse": 5.0}, LOCK)
    assert result["passed"] is True
    assert result["model_rmse"] == pytest.approx(5.0)
    assert result["baseline_rmse"] == pytest.approx(9.0)
    assert result["improvement"] == pytest.approx(4.0)


@pytest.mark.parametrize("rmse", [9.0, 9.0001, 12.0])
def test_gate_fails_when_rmse_is_not_below_baseline(rmse):
    result = baseline.gate({"rmse": rmse}, LOCK)
    assert result["passed"] is False


@pytest.mark.parametrize(
    "metrics",
    [
        {},
        {"rmse": None},
        {"rmse": "5.0 minutes"},
        {"rmse": math.nan},
        {"rmse": math.inf},
    ],
)
def test_gate_fails_closed_on_missing_or_bad_rmse(metrics):
    assert baseline.gate(metrics, LOCK)["passed"] is False


@pytest.mark.parametrize(
    "lock",
    [
        {},
        {"baseline_rmse": None},
        {"baseline_rmse": 0},
        {"baseline_rmse": -1.0},
        {"baseline_rmse": math.nan},
    ],
)
def test_gate_fails_closed_on_bad_baseline(lock):
    assert baseline.gate({"rmse": 1.0}, lock)["passed"] is False


def test_gate_does_not_use_the_unlocked_mean_baseline_in_the_metrics():
    # The metrics may carry the run's own mean baseline. Only the lock counts.
    metrics = {"rmse": 8.0, "rmse_mean_baseline": 7.0}
    result = baseline.gate(metrics, LOCK)
    assert result["passed"] is True
    assert result["baseline_rmse"] == pytest.approx(9.0)


def test_gate_reads_the_committed_lock():
    lock = baseline.read_baseline_lock(config.BASELINE_LOCK_PATH)
    below = lock["baseline_rmse"] - 1.0
    assert baseline.gate({"rmse": below}, lock)["passed"] is True
    assert baseline.gate({"rmse": lock["baseline_rmse"]}, lock)["passed"] is False
    json.dumps(baseline.gate({"rmse": below}, lock))  # the result is plain JSON
