"""Integration tests for the command-line interface (train, predict, evaluate, info,
pin-model).

Every test runs in a temporary folder with the network blocked. Config paths, the
MLflow store and the lock file all live under the temporary folder, so no test touches
real data, models or the committed lock file. Only the pin-model command (and
model.write_lock() called directly to prepare a lock) writes the lock file.
"""

import json
import socket
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from click.testing import CliRunner
from mlflow import MlflowClient

from taxi_mlops import config, data, model
from taxi_mlops.cli import cli

pytestmark = [pytest.mark.integration, pytest.mark.cli]

CUTOFF = "2024-01-02 00:00"
COMMANDS = ["train", "predict", "evaluate", "info", "pin-model"]
PREDICT_COLUMNS = {"PULocationID", "DOLocationID", "trip_distance"}


def make_raw(seed: int = 0) -> pd.DataFrame:
    """Tiny raw-schema frame: train rows before the cutoff, an embargo band, valid rows."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2024-01-01 00:00")
    pickups = [start + pd.Timedelta(minutes=10 * i) for i in range(80)]
    # Inside the 60 minute embargo before the cutoff: dropped by a time split.
    pickups += [pd.Timestamp(t) for t in ("2024-01-01 23:10", "2024-01-01 23:30")]
    pickups += [pd.Timestamp(CUTOFF) + pd.Timedelta(minutes=15 * i) for i in range(40)]
    n = len(pickups)
    distance = rng.uniform(0.5, 10, n)
    minutes = np.clip(3 * distance + rng.normal(0, 0.5, n), 2, 55)
    df = pd.DataFrame(
        {
            "lpep_pickup_datetime": pd.to_datetime(pickups),
            "lpep_dropoff_datetime": pd.to_datetime(pickups)
            + pd.to_timedelta(minutes, unit="m"),
            "PULocationID": rng.integers(1, 6, n),
            "DOLocationID": rng.integers(1, 6, n),
            "trip_distance": distance,
        }
    )
    # Dirty rows that data.clean() must drop: a 3 hour trip and a zero distance.
    dirty = df.iloc[:2].copy()
    dirty.loc[dirty.index[0], "lpep_dropoff_datetime"] = dirty.loc[
        dirty.index[0], "lpep_pickup_datetime"
    ] + pd.Timedelta(hours=3)
    dirty.loc[dirty.index[1], "trip_distance"] = 0.0
    return pd.concat([df, dirty], ignore_index=True)


def assert_no_traceback(result):
    assert "Traceback" not in result.output, result.output


def assert_clean_failure(result):
    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit), result.exception
    assert_no_traceback(result)
    assert len(result.stderr.strip().splitlines()) == 1, result.stderr


def read_any(path: Path) -> pd.DataFrame:
    try:
        return pd.read_parquet(path)
    except (pa.ArrowInvalid, pa.ArrowIOError):
        return pd.read_csv(path)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError("network blocked in tests")

    monkeypatch.setattr(socket.socket, "connect", refuse)


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def work(tmp_path, monkeypatch):
    """Temporary project folder with raw data; config and MLflow point inside it."""
    monkeypatch.chdir(tmp_path)
    raw = tmp_path / "data" / "raw.parquet"
    raw.parent.mkdir()
    make_raw().to_parquet(raw)
    monkeypatch.setattr(config, "RAW_DATA_PATH", raw)
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "models" / "model.skops")
    monkeypatch.setattr(config, "MODEL_LOCK_PATH", tmp_path / "lock" / "lock.json")
    monkeypatch.setattr(config, "SPLIT_CUTOFF", CUTOFF)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    return tmp_path


@pytest.fixture
def trained(runner, work):
    result = runner.invoke(cli, ["train", "--cutoff", CUTOFF, "--format", "json"])
    assert result.exit_code == 0, result.output
    assert not config.MODEL_LOCK_PATH.exists()
    return json.loads(result.stdout)


@pytest.fixture
def locked(trained):
    model.write_lock()
    return trained


def write_batch(path: Path, rows: int = 5, fmt: str = "parquet") -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "PULocationID": [1 + i % 5 for i in range(rows)],
            "DOLocationID": [1 + (i + 2) % 5 for i in range(rows)],
            "trip_distance": [1.2345 + 0.7311 * i for i in range(rows)],
        }
    )
    if fmt == "csv":
        frame.to_csv(path, index=False)
    else:
        frame.to_parquet(path)
    return frame


def test_train_command_writes_model(runner, work):
    result = runner.invoke(cli, ["train", "--cutoff", CUTOFF])

    assert result.exit_code == 0, result.output
    assert config.MODEL_PATH.is_file()
    assert config.MODEL_PATH.stat().st_size > 0
    client = MlflowClient(f"sqlite:///{work / 'mlflow.db'}")
    version = client.get_model_version_by_alias(
        config.MODEL_REGISTRY_NAME, config.MODEL_ALIAS
    )
    assert version.version
    assert "rmse" in result.stdout
    for text in (result.stdout, result.stderr):
        assert str(work) not in text
        assert str(work.resolve()) not in text
        assert str(Path.home()) not in text
    assert not config.MODEL_LOCK_PATH.exists()


def test_train_defaults_to_time_split(runner, work):
    cleaned = len(data.clean(data.load_raw(config.RAW_DATA_PATH), keep_pickup=True))

    default = runner.invoke(cli, ["train", "--format", "json"])
    assert default.exit_code == 0, default.output
    out = json.loads(default.stdout)
    assert out["split"] == "time"
    assert out["rows_train"] > 0 and out["rows_valid"] > 0
    assert out["rows_train"] + out["rows_valid"] < cleaned

    rand = runner.invoke(cli, ["train", "--split", "random", "--format", "json"])
    assert rand.exit_code == 0, rand.output
    out = json.loads(rand.stdout)
    assert out["split"] == "random"
    assert out["rows_train"] + out["rows_valid"] == cleaned

    bogus = runner.invoke(cli, ["train", "--split", "bogus"])
    assert bogus.exit_code == 2, bogus.output


def test_predict_has_no_model_option_and_loads_by_alias(runner, locked, work):
    helptext = runner.invoke(cli, ["predict", "--help"]).output
    for option in ("--path", "--model", "--uri", "--version", "--hash"):
        assert option not in helptext
    assert runner.invoke(cli, ["predict", "--path", "x", "--pu", "1"]).exit_code == 2

    single = runner.invoke(
        cli, ["predict", "--pu", "2", "--do", "3", "--distance", "4.2"]
    )
    assert single.exit_code == 0, single.output
    float(single.stdout.strip())

    for fmt in ("parquet", "csv"):
        source = work / "data" / f"batch.{fmt}"
        out_path = work / "out" / f"pred_{fmt}.{fmt}"
        frame = write_batch(source, rows=5, fmt=fmt)
        batch = runner.invoke(
            cli, ["predict", "--data", str(source), "--output", str(out_path)]
        )
        assert batch.exit_code == 0, batch.output
        out = read_any(out_path)
        assert len(out) == len(frame)
        assert {"prediction", "model_alias", "model_sha256"} <= set(out.columns)
        assert (out["model_alias"] == config.MODEL_ALIAS).all()
        assert (out["model_sha256"] == locked_sha()).all()
        for value in frame["trip_distance"]:
            assert f"{value:.4f}" not in batch.stdout
        assert len(batch.stdout.strip().splitlines()) <= 3


def locked_sha() -> str:
    return json.loads(config.MODEL_LOCK_PATH.read_text())["sha256"]


def test_evaluate_prints_rmse_and_baseline(runner, locked, work):
    result = runner.invoke(
        cli, ["evaluate", "--data", str(config.RAW_DATA_PATH), "--format", "json"]
    )
    assert result.exit_code == 0, result.output
    out = json.loads(result.stdout)
    assert out["rmse"] >= 0
    assert out["rmse_mean_baseline"] >= 0


def test_info_reads_lock_without_loading_model(runner, locked, monkeypatch):
    def refuse():
        raise AssertionError("info must not load the model")

    monkeypatch.setattr(model, "load_production_model", refuse)
    result = runner.invoke(cli, ["info", "--format", "json"])
    assert result.exit_code == 0, result.output
    lock = json.loads(config.MODEL_LOCK_PATH.read_text())
    out = json.loads(result.stdout)
    for key in ("model_name", "alias", "version", "sha256"):
        assert out[key] == lock[key]


def test_only_pin_model_writes_lock(runner, trained, work):
    lock = config.MODEL_LOCK_PATH
    batch = work / "data" / "batch.parquet"
    write_batch(batch)
    commands = [
        ["train", "--cutoff", CUTOFF],
        ["predict", "--pu", "1", "--do", "2", "--distance", "3.0"],
        ["evaluate", "--data", str(config.RAW_DATA_PATH)],
        ["info"],
        ["pin-model"],
    ]
    for args in commands:
        result = runner.invoke(cli, args)
        assert result.exit_code in (0, 1, 2), result.output
        assert not lock.exists(), args
    assert runner.invoke(cli, ["pin-model"]).exit_code == 2

    pinned = runner.invoke(cli, ["pin-model", "--confirm"])
    assert pinned.exit_code == 0, pinned.output
    assert lock.is_file()
    content = lock.read_bytes()
    assert set(json.loads(content)) >= {"model_name", "alias", "version", "sha256"}

    for args in commands[:4]:
        runner.invoke(cli, args)
        assert lock.read_bytes() == content, args


@pytest.mark.parametrize(
    "case",
    [
        "no_lock",
        "hash_mismatch",
        "missing_file",
        "missing_column",
        "empty_input",
        "train_missing_file",
        "evaluate_missing_column",
    ],
)
def test_cli_errors_are_clean(case, runner, trained, work):
    single = ["predict", "--pu", "1", "--do", "2", "--distance", "3.0"]
    if case != "no_lock":
        model.write_lock()
    if case == "no_lock":
        result = runner.invoke(cli, single)
    elif case == "hash_mismatch":
        lock = json.loads(config.MODEL_LOCK_PATH.read_text())
        lock["sha256"] = "0" * 64
        config.MODEL_LOCK_PATH.write_text(json.dumps(lock))
        result = runner.invoke(cli, single)
    elif case == "missing_file":
        result = runner.invoke(cli, ["predict", "--data", "missing.parquet"])
    elif case == "missing_column":
        source = work / "data" / "no_distance.csv"
        write_batch(source, fmt="csv")
        pd.read_csv(source).drop(columns=["trip_distance"]).to_csv(source, index=False)
        result = runner.invoke(cli, ["predict", "--data", str(source)])
        assert "trip_distance" in result.stderr
    elif case == "empty_input":
        source = work / "data" / "empty.csv"
        pd.DataFrame(columns=sorted(PREDICT_COLUMNS)).to_csv(source, index=False)
        result = runner.invoke(cli, ["predict", "--data", str(source)])
    elif case == "train_missing_file":
        result = runner.invoke(cli, ["train", "--data", "missing.parquet"])
    else:
        source = work / "data" / "raw_no_dropoff.parquet"
        make_raw().drop(columns=["lpep_dropoff_datetime"]).to_parquet(source)
        result = runner.invoke(cli, ["evaluate", "--data", str(source)])
        assert "lpep_dropoff_datetime" in result.stderr
    assert_clean_failure(result)


def test_predict_without_input_is_usage_error(runner, work):
    result = runner.invoke(cli, ["predict"])
    assert result.exit_code == 2, result.output
    assert_no_traceback(result)


@pytest.mark.parametrize("command", COMMANDS)
def test_help_exits_zero(runner, command):
    result = runner.invoke(cli, [command, "--help"])
    assert result.exit_code == 0, result.output


def test_root_help_version_and_unknown_command(runner):
    assert runner.invoke(cli, ["--help"]).exit_code == 0
    assert runner.invoke(cli, ["--version"]).exit_code == 0
    assert "--verbose" in runner.invoke(cli, ["--help"]).output
    assert runner.invoke(cli, ["no-such-command"]).exit_code == 2


def test_drift_report_command(runner, locked, work):
    reference, current = Path("data") / "jan.parquet", Path("data") / "feb.parquet"
    make_raw(seed=1).to_parquet(reference)
    make_raw(seed=2).to_parquet(current)

    result = runner.invoke(
        cli,
        [
            "drift-report",
            "--reference",
            str(reference),
            "--current",
            str(current),
            "--output",
            "reports/drift.html",
            "--format",
            "json",
        ],
    )

    assert result.exit_code == 0, result.output
    summary = json.loads(result.stdout)
    assert summary["reference_rows"] == len(data.clean(data.load_raw(reference)))
    assert summary["current_rows"] == len(data.clean(data.load_raw(current)))
    report = work / "reports" / "drift.html"
    assert report.is_file() and report.stat().st_size > 0
    for text in (result.stdout, result.stderr):
        assert str(work) not in text
        assert str(Path.home()) not in text
    assert "drift-report" in runner.invoke(cli, ["--help"]).output


def test_drift_shift_demo_command(runner, locked, work):
    reference, current = Path("data") / "jan.parquet", Path("data") / "feb.parquet"
    make_raw(seed=1).to_parquet(reference)
    make_raw(seed=2).to_parquet(current)

    result = runner.invoke(
        cli,
        [
            "drift-shift-demo",
            "--reference",
            str(reference),
            "--current",
            str(current),
            "--output",
            "reports/synthetic.html",
            "--format",
            "json",
        ],
    )

    assert result.exit_code == 0, result.output
    summary = json.loads(result.stdout)
    assert summary["synthetic"] is True
    assert "synthetic" in summary["report_name"].lower()
    assert "trip_distance" in summary["drift"]["drifted_columns"]
    report = work / "reports" / "synthetic.html"
    assert report.is_file() and report.stat().st_size > 0
    for text in (result.stdout, result.stderr):
        assert str(work) not in text
        assert str(Path.home()) not in text
    assert "drift-shift-demo" in runner.invoke(cli, ["--help"]).output
