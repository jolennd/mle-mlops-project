"""Data drift report: reference month against current month, as one HTML file.

The report covers the three model inputs and the model's prediction. Predictions
come from the production model loaded through model.load_production_model(), so the
hash check applies. January predictions are in-sample, because January is the
training month.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

from taxi_mlops import config, data, model

PREDICTION = "prediction"
CATEGORICAL = ["PULocationID", "DOLocationID"]
NUMERICAL = ["trip_distance", PREDICTION]
COLUMNS = CATEGORICAL + NUMERICAL

# The synthetic shift used to check that the report can see drift. All values are fixed.
SHIFT_SEED = 42
SHIFT_DISTANCE_FACTOR = 1.5
SHIFT_PICKUP_SHARE = 0.3
MAX_DISTANCE = 100.0  # the API limit for trip_distance, in miles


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


def shift_current(current: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Return a synthetic, deliberately shifted copy of the cleaned current trips.

    This data is artificial. It only shows that the drift report can detect drift when
    there is some, and says nothing about real trips or about the model.

    The shift is fixed and repeatable:
    - trip_distance is multiplied by SHIFT_DISTANCE_FACTOR and capped at MAX_DISTANCE;
    - each row independently has a SHIFT_PICKUP_SHARE chance, drawn with SHIFT_SEED,
      of getting the most common pickup zone of the reference, so about 30 percent
      of the rows overall, not exactly 30 percent; a row already in that zone counts
      as chosen but does not change;
    - dropoff zones and every other column are left as they are.

    Apply it to cleaned trips, before the model predicts. Neither input is changed.

    Raises:
        ValueError: when the reference frame is empty or has no valid pickup zones.
    """
    shifted = current.copy()
    shifted["trip_distance"] = (shifted["trip_distance"] * SHIFT_DISTANCE_FACTOR).clip(
        upper=MAX_DISTANCE
    )
    top_zone = reference["PULocationID"].value_counts().idxmax()
    moved = np.random.default_rng(SHIFT_SEED).random(len(shifted)) < SHIFT_PICKUP_SHARE
    shifted.loc[moved, "PULocationID"] = top_zone
    return shifted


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
