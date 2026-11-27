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

from taxi_mlops import config, data, features, model, pipeline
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


def _with_str_ids(df: pd.DataFrame) -> pd.DataFrame:
    return df.astype({"PULocationID": str, "DOLocationID": str})


def _predict(loaded, df: pd.DataFrame) -> list[float]:
    return [float(v) for v in loaded.predict(features.to_records(_with_str_ids(df)))]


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
    cleaned = _call(lambda: data.clean(data.load_raw(data_path), keep_pickup=True))
    if split == "time":
        train_df, valid_df = _call(
            pipeline.split_time, cleaned, cutoff, config.EMBARGO_MINUTES
        )
    else:
        train_df, valid_df = pipeline.split_random(cleaned, seed=seed)
    fitted, metrics = _call(model.train_model, train_df, valid_df)
    _call(model.save_model, fitted)
    version = _call(
        model.log_and_register,
        fitted,
        metrics,
        {"split": split, "rows_train": len(train_df), "rows_valid": len(valid_df)},
    )
    log.info("registered version %s", version)
    _emit(
        {
            "split": split,
            "rows_train": len(train_df),
            "rows_valid": len(valid_df),
            "rmse": metrics["rmse"],
            "rmse_mean_baseline": metrics["rmse_mean_baseline"],
            "version": version,
        },
        fmt,
    )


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
    loaded, sha = _call(model.load_production_model)
    values = _call(_predict, loaded, df)
    if data_path is None:
        click.echo(values[0])
        return
    result = df.copy()
    result["prediction"] = values
    result["model_alias"] = config.MODEL_ALIAS
    result["model_sha256"] = sha
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".csv":
        result.to_csv(out, index=False)
    else:
        result.to_parquet(out, index=False)
    click.echo(f"{len(result)} predictions written to {out.name}")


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
    cleaned = _call(lambda: data.clean(_read_table(data_path)))
    loaded, _ = _call(model.load_production_model)
    values = _call(_predict, loaded, cleaned)
    target = cleaned[data.TARGET]
    rmse = float(((target - pd.Series(values, index=target.index)) ** 2).mean() ** 0.5)
    baseline = float(((target - target.mean()) ** 2).mean() ** 0.5)
    click.echo(
        "Note: the baseline is the mean of this file's own labels, a reference only, "
        "not the locked baseline.",
        err=True,
    )
    _emit({"rmse": rmse, "rmse_mean_baseline": baseline, "rows": len(cleaned)}, fmt)


@cli.command()
@fmt_option
def info(fmt: str) -> None:
    """Show the pinned model from the lock file. Does not load the model."""
    lock_path = Path(config.MODEL_LOCK_PATH)
    if not lock_path.is_file():
        raise click.ClickException(f"lock file not found: {lock_path.name}")
    try:
        lock = json.loads(lock_path.read_text())
    except ValueError as exc:
        raise click.ClickException("lock file is not valid JSON") from exc
    keys = ("model_name", "alias", "version", "sha256")
    _emit({k: lock.get(k) for k in keys}, fmt)


@cli.command("pin-model")
@click.option("--confirm", is_flag=True, help="Required. Writes the lock file.")
@fmt_option
def pin_model(confirm: bool, fmt: str) -> None:
    """Pin the model behind the alias: write its name, version and hash to the lock."""
    if not confirm:
        raise click.UsageError("pin-model changes the lock file; pass --confirm")
    lock = _call(model.write_lock)
    _emit(lock, fmt)
