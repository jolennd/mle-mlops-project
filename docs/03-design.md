# Design
Components:
- Data: January and February 2024 Parquet files, downloaded with a recorded hash, versioned with DVC (files only, no database).
- Package `src/`: cleaning, label, features, split, train, artifacts, and a click CLI with a train command.
- MLflow: local tracking and registry on 127.0.0.1 (port 5001), model registered under an alias.
- API: loads the model by alias after a hash check, one prediction endpoint, states the historical replay scope.
- CI/CD (required later): GitHub Actions retraining and logging to MLflow.
- Monitoring (required later): Prometheus metrics from the API, a Grafana dashboard, an Evidently report comparing January (reference) with February (current).

Handoffs (who owns which files, and what each step hands to the next):
- Refactor to training: importable, pure preprocessing functions whose output equals the notebook's on a fixed sample.
- Data to training: the DVC-tracked January file and the exploration findings file (training rows only).
- Training to API: a model artifact carrying feature schema, version and locked metrics, registered under an alias.
- API to monitoring: request logs and prediction metrics.

Not built: database, transform tool, orchestrator, resource API, containers, tuning, deploy target. See ADRs 0002 to 0004. The axes set to later are revisited only with a new ADR.
