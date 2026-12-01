"""The drift report must flag drift when there is some, and stay quiet when there is none.

The shifted batch is synthetic: the real February trips after a fixed, artificial shift
(see drift.shift_current). It is compared with the real January reference, through the
same path the drift-shift-demo command uses. The result only shows that the report can
detect drift. It says nothing about real trips or about the model.

The unshifted run is the control: the same code, the same February rows, no shift.
Both runs use the real files and the real saved model, so they run in make test and
not in make test-fast. The checks are qualitative: no exact scores.
"""

from types import SimpleNamespace

import pytest

from taxi_mlops import config, drift

pytestmark = [pytest.mark.integration, pytest.mark.data, pytest.mark.model]

SHIFTED_COLUMNS = {"trip_distance", "PULocationID", "prediction"}


@pytest.fixture(scope="module")
def shifted(tmp_path_factory):
    """One shifted report, written to the configured synthetic path (moved to a temp folder)."""
    default_path = config.DRIFT_SYNTHETIC_REPORT_PATH
    target = tmp_path_factory.mktemp("synthetic") / default_path.name
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(config, "DRIFT_SYNTHETIC_REPORT_PATH", target)
        result = drift.write_shifted_report()
    return SimpleNamespace(result=result, default_path=default_path, target=target)


@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    """The control: the same code and the same February rows, without the shift."""
    output = tmp_path_factory.mktemp("baseline") / "baseline.html"
    return drift.write_report(output=output)


def test_shifted_batch_flags_drift(shifted):
    result, found = shifted.result, shifted.result["drift"]

    for column in SHIFTED_COLUMNS:
        assert found["columns"][column]["drifted"] is True, column
    assert found["columns"]["DOLocationID"]["drifted"] is False
    assert set(found["drifted_columns"]) == SHIFTED_COLUMNS
    assert found["drifted_share"] >= found["share_limit"]
    for entry in found["columns"].values():
        assert set(entry) >= {"test", "score", "threshold", "drifted"}

    # The report is labelled synthetic in its name and in its file, under reports/monitoring.
    assert result["synthetic"] is True
    assert "synthetic" in result["report_name"].lower()
    relative = shifted.default_path.relative_to(config.REPO_ROOT)
    assert relative.parts[:2] == ("reports", "monitoring")
    assert "synthetic" in relative.name.lower()
    assert relative != config.DRIFT_REPORT_PATH.relative_to(config.REPO_ROOT)
    assert shifted.target.is_file() and shifted.target.stat().st_size > 0


def test_baseline_batch_does_not_flag_drift(baseline):
    found = baseline["drift"]

    assert found["drifted_count"] == 0
    assert found["drifted_columns"] == []
    assert not any(entry["drifted"] for entry in found["columns"].values())
