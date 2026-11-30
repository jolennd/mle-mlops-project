# Project brief
Kind (ml | pipeline): ml
Problem: Predict how long a NYC green taxi trip lasts, in minutes, from pickup zone, dropoff zone and trip distance. Around this model, build a reproducible workflow: DVC data versioning, MLflow tracking and registry, GitHub Actions retraining, an API, and monitoring with Evidently, Prometheus and Grafana. The starting point is `01-train-ml-model.ipynb`.
Users: Course reviewers who run and inspect the workflow, and API clients that replay completed trips.
Constraints: Runs on one laptop. Every port is bound to 127.0.0.1. No secrets in files. No personal data (zone IDs and timestamps only). Configuration only from the environment. The repository becomes public on Tuesday 1 December 2026, so committed files and commit messages describe the project only.

Scope note: `trip_distance` is the taximeter distance measured during the trip, not an estimate available at pickup. This is a historical replay model for completed trips, not a pickup-time estimator. The API, its documentation and the monitoring results must say so.

## Fill this block when kind is ml
Label and definition: `duration` = dropoff time minus pickup time (`lpep_dropoff_datetime` - `lpep_pickup_datetime`), in minutes. Features: `PULocationID` and `DOLocationID` (as categories), `trip_distance` (miles). Rows with duration outside 1 to 60 minutes or distance outside 0.1 to 100 miles are removed, as in the notebook.
Label horizon (how far ahead of the prediction time the label is measured): The label is known when the trip ends, at most 60 minutes after pickup.
Split unit (the group kept whole in one split, for example a customer or a month): Time, by pickup date. Train on earlier days, test on later days of January 2024. The cutoff date is set when training is rebuilt and recorded in `config.py`.
Embargo: 60 minutes (at least the label horizon). Trips whose pickup is inside the embargo before the cutoff are dropped from training.
Primary metric: RMSE in minutes.
Baseline to beat: The training mean (a constant prediction). Reference to reproduce: the notebook's linear regression, run unchanged, with its RMSE and row counts recorded before any refactoring.

## Data
Training: TLC green taxi Parquet, January 2024. Current data for drift monitoring: February 2024. Details in `docs/02-data-sources.md`.

## Known leakage finding
The notebook uses a random 80/20 split (`train_test_split`, `random_state=42`). Trips close in time can land on both sides. The baseline reproduces this split to match the notebook. The finding is recorded in ADR 0001 and fixed with the time split above when training is rebuilt.

## Stack
database later, transform later, orchestrator later, cli click, registry mlflow, deploy later, monitoring prometheus-grafana. See `stack.toml`.

## Plan
- Run: refactor, data (files only: download with a recorded hash, exploration on training rows only), train and lock, predict endpoint, CI/CD retraining (ADR 0011), monitoring with Prometheus, Grafana and Evidently (ADR 0012).
- Skipped, one ADR each: tuning (ADR 0002), resource API (ADR 0003), containers for the API (ADR 0004, amended by ADR 0012 for the monitoring services only).
- Optional: a drift report on a deliberately shifted, synthetic batch (O1, done, see docs/06-monitoring.md). Retraining triggered by drift (O2) is skipped by decision and not built.
