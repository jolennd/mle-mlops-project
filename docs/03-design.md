# Design
Components:
- Data: January and February 2024 Parquet files, downloaded with a recorded hash, versioned with DVC (files only, no database).
- Package `src/`: cleaning, label, features, split, train, artifacts, and a click CLI with a train command.
- MLflow: local tracking and registry on 127.0.0.1 (port 5001), model registered under an alias.
- API: loads the model by alias after a hash check, one prediction endpoint, states the historical replay scope.
- CI/CD: GitHub Actions retraining, a quality gate against the locked baseline, and logging to a runner-local MLflow store (ADR 0011). The model is not promoted in CI.
- Monitoring: Prometheus metrics at /metrics on the API port, a Grafana dashboard provisioned from files, and an Evidently report comparing January (reference) with February (current). Prometheus and Grafana run in containers with every port on 127.0.0.1; the API stays on the host (ADR 0012).

Handoffs (who owns which files, and what each step hands to the next):
- Refactor to training: importable, pure preprocessing functions whose output equals the notebook's on a fixed sample.
- Data to training: the DVC-tracked January file and the exploration findings file (training rows only).
- Training to API: a model artifact carrying feature schema, version and locked metrics, registered under an alias.
- API to monitoring: Prometheus metrics at /metrics on the API port (request count, latency, errors and predicted durations). The drift report reads the data files and the production model, not request logs.

Not built: database, transform tool, orchestrator, resource API, a container image of the API, tuning, deploy target. Containers are used only for Prometheus and Grafana (ADR 0012). See ADRs 0002 to 0004. The axes set to later are revisited only with a new ADR.
