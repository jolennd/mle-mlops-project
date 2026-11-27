"""Exploration on the training rows only: counts, ranges and missing rates as text.

The training rows are the time split's training side (pickup before the cutoff minus the
embargo). Rows after that point are never read into any number. The output has no data
rows, no plots and no file paths.

Run: python -m taxi_mlops.eda [--write docs/05-exploration-findings.md]
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from taxi_mlops import config
from taxi_mlops.data import PICKUP, clean, load_raw
from taxi_mlops.pipeline import split_time

DROPOFF = "lpep_dropoff_datetime"
RANGE_COLUMNS = [PICKUP, "trip_distance", "PULocationID", "DOLocationID"]


def _range(series: pd.Series) -> dict:
    low, high = series.min(), series.max()
    if isinstance(low, pd.Timestamp):
        return {"min": str(low), "max": str(high)}
    return {"min": round(float(low), 2), "max": round(float(high), 2)}


def compute_findings(raw: pd.DataFrame, cutoff, embargo_minutes: int) -> dict:
    """Counts, ranges and missing rates computed on the training rows of `raw`."""
    training, _ = split_time(raw, cutoff, embargo_minutes)
    duration = (training[DROPOFF] - training[PICKUP]).dt.total_seconds() / 60
    ranges = {c: _range(training[c]) for c in RANGE_COLUMNS if c in training}
    ranges["duration_minutes"] = _range(duration)
    return {
        "cutoff": str(pd.Timestamp(cutoff)),
        "embargo_minutes": int(embargo_minutes),
        "training_rows": len(training),
        "rows_after_cleaning": len(clean(training)),
        "ranges": ranges,
        "missing_rates": {c: float(r) for c, r in training.isna().mean().items()},
    }


def render_findings(findings: dict) -> str:
    """Text of the findings: no data rows, no plots, no paths."""
    train_end = pd.Timestamp(findings["cutoff"]) - pd.Timedelta(
        minutes=findings["embargo_minutes"]
    )
    lines = [
        "# Exploration findings",
        "",
        (
            "Computed on the training rows only: trips with pickup before "
            f"{train_end} (the cutoff {findings['cutoff']} minus an embargo of "
            f"{findings['embargo_minutes']} minutes). Later rows are not used in any number."
        ),
        "",
        "## Counts",
        f"- Training rows before cleaning: {findings['training_rows']}",
        (
            "- Training rows after cleaning (duration 1 to 60 minutes, "
            f"distance 0.1 to 100 miles): {findings['rows_after_cleaning']}"
        ),
        "",
        "## Ranges (training rows before cleaning)",
    ]
    for name, rng in findings["ranges"].items():
        lines.append(f"- {name}: {rng['min']} to {rng['max']}")
    lines += ["", "## Missing rates (share of training rows)"]
    for name, rate in findings["missing_rates"].items():
        lines.append(f"- {name}: {rate:.4f}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print findings on the training rows.")
    parser.add_argument("--write", help="also write the text to this file")
    args = parser.parse_args(argv)
    raw = load_raw(config.RAW_DATA_PATH)
    text = render_findings(
        compute_findings(raw, config.SPLIT_CUTOFF, config.EMBARGO_MINUTES)
    )
    print(text, end="")
    if args.write:
        Path(args.write).write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
