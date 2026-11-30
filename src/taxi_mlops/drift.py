"""Data drift report: reference month against current month, as one HTML file.

The report covers the three model inputs and the model's prediction. Predictions
come from the production model loaded through model.load_production_model(), so the
hash check applies. January predictions are in-sample, because January is the
training month.
"""

from pathlib import Path

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

from taxi_mlops import config, data, model

PREDICTION = "prediction"
CATEGORICAL = ["PULocationID", "DOLocationID"]
NUMERICAL = ["trip_distance", PREDICTION]
COLUMNS = CATEGORICAL + NUMERICAL


def _raw_path(partition: str) -> Path:
    name = config.DOWNLOAD_FILE_PATTERN.format(partition=partition)
    return config.STAGING_DIR / name


def _require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"file not found: {path.name}")
    return path


def _display(path: Path) -> str:
    """The path relative to the repository when inside it, so no home path is printed."""
    try:
        return path.relative_to(config.REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def prepare(raw: pd.DataFrame, loaded) -> pd.DataFrame:
    """Clean raw trips like training does and add the model's prediction."""
    cleaned = data.clean(raw)
    frame = cleaned[data.KEY_COLUMNS].copy()
    frame[PREDICTION] = model._predict_values(loaded, cleaned)
    return frame[COLUMNS]


def render_report(
    reference: pd.DataFrame, current: pd.DataFrame, output: str | Path
) -> None:
    """Write the drift report as HTML. Current data goes first in Evidently's run."""
    definition = DataDefinition(
        numerical_columns=NUMERICAL, categorical_columns=CATEGORICAL
    )
    reference_set = Dataset.from_pandas(reference[COLUMNS], data_definition=definition)
    current_set = Dataset.from_pandas(current[COLUMNS], data_definition=definition)
    snapshot = Report([DataDriftPreset()]).run(current_set, reference_set)

    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Evidently writes only when it is given a string path.
    snapshot.save_html(str(target))


def write_report(
    reference_path: str | Path | None = None,
    current_path: str | Path | None = None,
    output: str | Path | None = None,
) -> dict:
    """Build the report from two raw files; the defaults are the first two partitions."""
    reference_file = _require_file(
        Path(reference_path) if reference_path else _raw_path(config.PARTITIONS[0])
    )
    current_file = _require_file(
        Path(current_path) if current_path else _raw_path(config.PARTITIONS[1])
    )
    target = Path(output) if output else config.DRIFT_REPORT_PATH

    loaded, _ = model.load_production_model()
    reference = prepare(data.load_raw(reference_file), loaded)
    current = prepare(data.load_raw(current_file), loaded)
    render_report(reference, current, target)

    return {
        "reference_file": reference_file.name,
        "current_file": current_file.name,
        "reference_rows": len(reference),
        "current_rows": len(current),
        "columns": list(COLUMNS),
        "output": _display(target),
    }
