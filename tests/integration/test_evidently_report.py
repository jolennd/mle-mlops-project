"""R22: the Evidently drift report, January (reference) against February (current).

The report covers the three model inputs and the model's prediction column. The
predictions come from the production model loaded through model.load_production_model(),
so the hash check applies. January predictions are in-sample, because January is the
training month: read the prediction drift as the shift between the two months, not as
a measure of model quality.

Tests marked data and model use the real files and the real saved model, so they are
left out of make test-fast. The others use small synthetic frames and a stub model.
"""

import getpass
import importlib
import importlib.util
import re
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from taxi_mlops import config, data, model

pytestmark = pytest.mark.integration

COLUMNS = ["PULocationID", "DOLocationID", "trip_distance", "prediction"]
MAX_REPORT_BYTES = 5_000_000
EMAIL = "[A-Za-z0-9._%+-]+" + "@" + r"[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
# An author address inside a bundled JavaScript library of the report, not project data.
LIBRARY_EMAILS = {"jake" + "@" + "alogicalparadox" + ".com"}
FAKE_SHA = "ab" * 32


def _load_find_home_paths():
    """Reuse the home-path finder from the notebook tests, which sit in another folder."""
    path = Path(__file__).resolve().parents[1] / "unit" / "test_notebook_thin.py"
    spec = importlib.util.spec_from_file_location("notebook_thin_helpers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.find_home_paths


find_home_paths = _load_find_home_paths()


class FakeModel:
    def predict(self, records):
        return [2.0 * float(r["trip_distance"]) for r in records]


def synthetic_frame(seed: int, shift: float = 0.0, rows: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    distance = rng.uniform(0.5, 10, rows) + shift
    return pd.DataFrame(
        {
            "PULocationID": rng.integers(1, 6, rows).astype(str),
            "DOLocationID": rng.integers(1, 6, rows).astype(str),
            "trip_distance": distance,
            "prediction": 3 * distance,
        }
    )


def raw_frame(seed: int, rows: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pickups = pd.Timestamp("2024-01-01") + pd.to_timedelta(
        np.arange(rows) * 10, unit="m"
    )
    distance = rng.uniform(0.5, 10, rows)
    minutes = np.clip(3 * distance, 2, 55)
    return pd.DataFrame(
        {
            "lpep_pickup_datetime": pickups,
            "lpep_dropoff_datetime": pickups + pd.to_timedelta(minutes, unit="m"),
            "PULocationID": rng.integers(1, 6, rows),
            "DOLocationID": rng.integers(1, 6, rows),
            "trip_distance": distance,
        }
    )


@pytest.fixture(scope="module")
def real_report(tmp_path_factory):
    """One report from the real files and the real saved model, built once."""
    from taxi_mlops import drift

    output = tmp_path_factory.mktemp("report") / "drift.html"
    summary = drift.write_report(output=output)
    return SimpleNamespace(
        summary=summary, path=output, html=output.read_text(encoding="utf-8")
    )


@pytest.fixture
def reload_config(monkeypatch):
    def apply(**env):
        monkeypatch.delenv("DRIFT_REPORT_PATH", raising=False)
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        return importlib.reload(config)

    yield apply
    monkeypatch.undo()
    importlib.reload(sys.modules["taxi_mlops.config"])


@pytest.mark.data
@pytest.mark.model
def test_report_written(real_report):
    assert real_report.path.is_file()
    assert real_report.summary["columns"] == COLUMNS
    assert "<html" in real_report.html.lower()
    for column in COLUMNS:
        assert column in real_report.html, column


@pytest.mark.data
@pytest.mark.model
def test_reference_is_january_current_is_february(real_report):
    summary = real_report.summary
    reference_month, current_month = config.PARTITIONS[:2]
    assert (reference_month, current_month) == ("2024-01", "2024-02")

    pattern = config.DOWNLOAD_FILE_PATTERN
    reference_name = pattern.format(partition=reference_month)
    current_name = pattern.format(partition=current_month)
    assert summary["reference_file"] == reference_name
    assert summary["current_file"] == current_name

    expected_reference = len(
        data.clean(data.load_raw(config.STAGING_DIR / reference_name))
    )
    expected_current = len(data.clean(data.load_raw(config.STAGING_DIR / current_name)))
    assert summary["reference_rows"] == expected_reference
    assert summary["current_rows"] == expected_current
    # Different counts, so a swapped pair would fail the two checks above.
    assert expected_reference != expected_current


@pytest.mark.data
@pytest.mark.model
def test_report_has_no_home_paths_or_personal_data(real_report):
    html = real_report.html

    assert find_home_paths(html) == []
    assert str(config.REPO_ROOT) not in html
    assert str(Path.home()) not in html

    names = {Path.home().name, getpass.getuser()}
    for name in (n for n in names if len(n) >= 4):
        pattern = r"(?<![A-Za-z0-9])" + re.escape(name) + r"(?![A-Za-z0-9])"
        assert re.search(pattern, html) is None, "the local user name is in the report"

    email = subprocess.run(
        ["git", "config", "user.email"],
        check=False,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if email:
        assert email not in html

    assert set(re.findall(EMAIL, html)) <= LIBRARY_EMAILS


@pytest.mark.data
@pytest.mark.model
def test_report_is_under_five_megabytes(real_report):
    assert real_report.path.stat().st_size < MAX_REPORT_BYTES


def test_report_path_from_environment(reload_config, monkeypatch, tmp_path):
    cfg = reload_config()
    relative = cfg.DRIFT_REPORT_PATH.relative_to(cfg.REPO_ROOT)
    assert relative.parts[:2] == ("reports", "monitoring")
    assert relative.suffix == ".html"

    cfg = reload_config(DRIFT_REPORT_PATH="elsewhere/report.html")
    assert cfg.DRIFT_REPORT_PATH == Path("elsewhere/report.html")

    # With no output argument, the report goes to the configured path.
    from taxi_mlops import drift

    monkeypatch.setattr(model, "load_production_model", lambda: (FakeModel(), FAKE_SHA))
    target = tmp_path / "out" / "configured.html"
    monkeypatch.setattr(config, "DRIFT_REPORT_PATH", target)
    reference, current = tmp_path / "jan.parquet", tmp_path / "feb.parquet"
    raw_frame(1).to_parquet(reference)
    raw_frame(2).to_parquet(current)

    drift.write_report(reference_path=reference, current_path=current)

    assert target.is_file() and target.stat().st_size > 0


def test_report_builds_without_network(monkeypatch, tmp_path):
    from taxi_mlops import drift

    def refuse(*args, **kwargs):
        raise OSError("network blocked in tests")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    output = tmp_path / "report.html"

    drift.render_report(synthetic_frame(1), synthetic_frame(2, shift=3.0), output)

    assert output.stat().st_size > 0
    assert "trip_distance" in output.read_text(encoding="utf-8")
