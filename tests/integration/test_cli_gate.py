"""R19: the check-gate command only parses options, calls the package and prints."""

import json

import pytest
from click.testing import CliRunner

from taxi_mlops.cli import cli

pytestmark = [pytest.mark.integration, pytest.mark.cli]


@pytest.fixture
def files(tmp_path):
    lock = tmp_path / "baseline_lock.json"
    lock.write_text(json.dumps({"metric": "rmse_minutes", "baseline_rmse": 9.0}))
    return tmp_path, lock


def _metrics(tmp_path, **values):
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(values))
    return path


def _run(*args):
    return CliRunner().invoke(cli, ["check-gate", *args])


def test_command_is_listed():
    result = CliRunner().invoke(cli, ["--help"])
    assert "check-gate" in result.output


def test_pass_exits_zero_and_prints_the_numbers(files):
    tmp_path, lock = files
    metrics = _metrics(tmp_path, rmse=5.0, rmse_mean_baseline=9.1)
    result = _run("--metrics", str(metrics), "--lock", str(lock))
    assert result.exit_code == 0, result.output
    assert "5.0" in result.output and "9.0" in result.output
    assert "pass" in result.output.lower()


def test_fail_exits_one_and_says_so(files):
    tmp_path, lock = files
    metrics = _metrics(tmp_path, rmse=9.5)
    result = _run("--metrics", str(metrics), "--lock", str(lock))
    assert result.exit_code == 1
    assert "fail" in result.output.lower()


def test_json_format(files):
    tmp_path, lock = files
    metrics = _metrics(tmp_path, rmse=5.0)
    result = _run("--metrics", str(metrics), "--lock", str(lock), "--format", "json")
    assert result.exit_code == 0
    body = json.loads(result.stdout)
    assert body["passed"] is True
    assert body["model_rmse"] == pytest.approx(5.0)
    assert body["baseline_rmse"] == pytest.approx(9.0)


def test_lock_defaults_to_the_committed_baseline_lock(files):
    tmp_path, _ = files
    metrics = _metrics(tmp_path, rmse=0.5)
    result = _run("--metrics", str(metrics))
    assert result.exit_code == 0, result.output


def test_missing_metrics_file_is_one_readable_line(files):
    tmp_path, lock = files
    result = _run("--metrics", str(tmp_path / "absent.json"), "--lock", str(lock))
    assert result.exit_code == 1
    assert "Traceback" not in result.output
    assert str(tmp_path) not in result.output  # file names only, no paths


def test_missing_lock_file_is_one_readable_line(files):
    tmp_path, _ = files
    metrics = _metrics(tmp_path, rmse=5.0)
    result = _run("--metrics", str(metrics), "--lock", str(tmp_path / "absent.json"))
    assert result.exit_code == 1
    assert "Traceback" not in result.output


def test_metrics_without_rmse_fail_the_gate(files):
    tmp_path, lock = files
    metrics = _metrics(tmp_path, rows_train=10)
    result = _run("--metrics", str(metrics), "--lock", str(lock))
    assert result.exit_code == 1


def test_command_never_writes_the_lock(files):
    tmp_path, lock = files
    before = lock.read_text()
    _run("--metrics", str(_metrics(tmp_path, rmse=5.0)), "--lock", str(lock))
    assert lock.read_text() == before
    assert not (tmp_path / "model_lock.json").exists()
