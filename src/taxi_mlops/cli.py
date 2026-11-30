"""Command-line interface for the duration model. Thin layer: parse options, call the
package, print.

Results go to standard output, logs and errors to standard error. Defaults are read
from config at call time. Only pin-model writes the lock file. Predict loads the
model only through model.load_production_model().
"""

import json
import logging
import os
from importlib import metadata
from pathlib import Path

import click
import pandas as pd
from mlflow.exceptions import MlflowException

from taxi_mlops import baseline, config, data, features, model
from taxi_mlops.verify_model import ModelVerificationError

log = logging.getLogger(__name__)
EXPECTED = (
    FileNotFoundError,
    ValueError,
    KeyError,
    ModelVerificationError,
    MlflowException,
)
INPUT_COLUMNS = features.FEATURES


def _version() -> str:
    try:
        return metadata.version("mle-mlops-project")
    except metadata.PackageNotFoundError:
        return "unknown"


def _call(fn, *args, **kwargs):
    """Turn an expected failure into one readable line and exit code 1."""
    try:
        return fn(*args, **kwargs)
    except click.ClickException:
        raise
    except KeyError as exc:
        raise click.ClickException(f"missing column: {exc.args[0]}") from exc
    except EXPECTED as exc:
        message = " ".join(str(exc).split()) or type(exc).__name__
        raise click.ClickException(message) from exc


def _emit(result: dict, fmt: str) -> None:
    if fmt == "json":
        click.echo(json.dumps(result, default=str))
        return
    width = max(len(k) for k in result)
    for key, value in result.items():
        click.echo(f"{key:<{width}}  {value}")


def _require_file(path: str) -> Path:
    file = Path(path)
    if not file.is_file():
        raise click.ClickException(f"file not found: {file.name}")
    return file


def _read_table(path: str) -> pd.DataFrame:
    file = _require_file(path)
    if file.suffix.lower() == ".csv":
        return pd.read_csv(file)
    return pd.read_parquet(file)


def _read_batch(path: str) -> pd.DataFrame:
    df = _read_table(path)
    missing = [c for c in INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
    if df.empty:
        raise ValueError("input file has no rows")
    return df


fmt_option = click.option(
    "--format", "fmt", type=click.Choice(["text", "json"]), default="text"
)


@click.group()
@click.version_option(version=_version(), prog_name="taxi_mlops")
@click.option(
    "--verbose", "-v", is_flag=True, help="Show debug logs on standard error."
)
def cli(verbose: bool) -> None:
    """Train, use and inspect the ride duration model."""
    # Keep progress bars off standard error so a failure prints one line.
    os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    logging.basicConfig(level=logging.DEBUG if verbose else logging.WARNING)


@cli.command()
@click.option(
    "--data",
    "-d",
    "data_path",
    default=lambda: str(config.RAW_DATA_PATH),
    show_default="config.RAW_DATA_PATH",
    help="Raw trip data file.",
)
@click.option(
    "--split",
    type=click.Choice(["time", "random"]),
    default="time",
    show_default=True,
    help="Time split with embargo, or an explicit random split.",
)
@click.option(
    "--cutoff",
    default=lambda: config.SPLIT_CUTOFF,
    show_default="config.SPLIT_CUTOFF",
    help="Validation starts at this time (time split).",
)
@click.option("--seed", type=int, default=42, show_default=True, help="Random split.")
@fmt_option
def train(data_path: str, split: str, cutoff: str, seed: int, fmt: str) -> None:
    """Fit on the training part, save the model and register it."""
    _require_file(data_path)
    raw = _call(data.load_raw, data_path)
    result = _call(
        model.train_and_register,
        raw,
        split=split,
        cutoff=cutoff,
        embargo_minutes=config.EMBARGO_MINUTES,
        seed=seed,
    )
    log.info("registered version %s", result["version"])
    _emit(result, fmt)


@cli.command()
@click.option("--data", "-d", "data_path", default=None, help="Batch input file.")
@click.option("--pu", type=int, default=None, help="Pickup location id.")
@click.option("--do", type=int, default=None, help="Dropoff location id.")
@click.option("--distance", type=float, default=None, help="Trip distance.")
@click.option(
    "--output",
    "-o",
    default=None,
    help="Predictions file (required for a batch). Parquet, or CSV if it ends in .csv.",
)
def predict(
    data_path: str | None,
    pu: int | None,
    do: int | None,
    distance: float | None,
    output: str | None,
) -> None:
    """Predict the duration in minutes for one trip or a batch file."""
    singles = (pu, do, distance)
    if data_path is None:
        if any(v is None for v in singles):
            raise click.UsageError("give --data, or all of --pu, --do and --distance")
        df = pd.DataFrame(
            {"PULocationID": [pu], "DOLocationID": [do], "trip_distance": [distance]}
        )
    else:
        if any(v is not None for v in singles):
            raise click.UsageError("give either --data or the single trip options")
        df = _call(_read_batch, data_path)
        if output is None:
            raise click.UsageError("a batch needs --output")
    if data_path is None:
        result = _call(model.predict_batch, df)
        click.echo(result["prediction"].iloc[0])
        return
    result = _call(model.predict_batch, df, output)
    click.echo(f"{len(result)} predictions written to {Path(output).name}")


@cli.command()
@click.option(
    "--data",
    "-d",
    "data_path",
    default=lambda: str(config.RAW_DATA_PATH),
    show_default="config.RAW_DATA_PATH",
    help="Raw trip data file with labels.",
)
@fmt_option
def evaluate(data_path: str, fmt: str) -> None:
    """Print rmse of the production model and of a mean baseline.

    On rows the model trained on this is a smoke test, not an estimate.
    """
    raw = _call(_read_table, data_path)
    result = _call(model.evaluate_production, raw)
    click.echo(
        "Note: the baseline is the mean of this file's own labels, a reference only, "
        "not the locked baseline.",
        err=True,
    )
    _emit(result, fmt)


@cli.command("check-gate")
@click.option(
    "--metrics",
    "metrics_path",
    required=True,
    help="Metrics JSON file from a training run.",
)
@click.option(
    "--lock",
    "lock_path",
    default=lambda: str(config.BASELINE_LOCK_PATH),
    show_default="config.BASELINE_LOCK_PATH",
    help="Baseline lock file.",
)
@fmt_option
def check_gate(metrics_path: str, lock_path: str, fmt: str) -> None:
    """Exit 1 unless the model RMSE is below the locked baseline. Writes nothing."""
    metrics = _call(json.loads, _require_file(metrics_path).read_text())
    if not isinstance(metrics, dict):
        raise click.ClickException("metrics file must hold a JSON object")
    lock = _call(baseline.read_baseline_lock, _require_file(lock_path))
    result = baseline.gate(metrics, lock)
    _emit({"result": "pass" if result["passed"] else "fail", **result}, fmt)
    if not result["passed"]:
        raise SystemExit(1)


@cli.command("drift-report")
@click.option(
    "--reference",
    default=None,
    help="Raw trip data file used as reference. Default: the first partition.",
)
@click.option(
    "--current",
    default=None,
    help="Raw trip data file compared with the reference. Default: the second partition.",
)
@click.option(
    "--output",
    default=None,
    show_default="config.DRIFT_REPORT_PATH",
    help="HTML report file to write.",
)
@fmt_option
def drift_report(
    reference: str | None, current: str | None, output: str | None, fmt: str
) -> None:
    """Write an HTML data drift report of the inputs and the model's predictions."""
    from taxi_mlops import drift

    _emit(_call(drift.write_report, reference, current, output), fmt)


@cli.command("drift-shift-demo")
@click.option(
    "--reference",
    default=None,
    help="Raw trip data file used as reference. Default: the first partition.",
)
@click.option(
    "--current",
    default=None,
    help="Raw trip data file that gets the synthetic shift. Default: the second partition.",
)
@click.option(
    "--output",
    default=None,
    show_default="config.DRIFT_SYNTHETIC_REPORT_PATH",
    help="HTML report file to write.",
)
@fmt_option
def drift_shift_demo(
    reference: str | None, current: str | None, output: str | None, fmt: str
) -> None:
    """Write a drift report on an artificially shifted batch, to check drift is seen.

    The shifted batch is synthetic. The result says nothing about real trips.
    """
    from taxi_mlops import drift

    _emit(_call(drift.write_shifted_report, reference, current, output), fmt)


@cli.command()
@fmt_option
def info(fmt: str) -> None:
    """Show the pinned model from the lock file. Does not load the model."""
    _emit(_call(model.read_lock), fmt)


@cli.command("pin-model")
@click.option("--confirm", is_flag=True, help="Required. Writes the lock file.")
@fmt_option
def pin_model(confirm: bool, fmt: str) -> None:
    """Pin the model behind the alias: write its name, version and hash to the lock."""
    if not confirm:
        raise click.UsageError("pin-model changes the lock file; pass --confirm")
    lock = _call(model.write_lock)
    _emit(lock, fmt)
