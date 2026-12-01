# MLOps Project

This project turns a notebook that predicts New York green taxi trip duration into a small, tested and monitored service. The model is a linear regression on pickup zone, drop-off zone and trip distance, trained on January 2024 trips. Around it, the repository adds:

- Training code with one repeatable command and a time-based split.
- Data versioning with DVC, and run tracking and a model registry with MLflow.
- A local prediction API (FastAPI) that only loads a model whose hash matches a pinned value.
- GitHub Actions that run the tests on every push and can retrain the model on demand, with a quality gate.
- Monitoring with Prometheus and Grafana, and an Evidently drift report that compares January with February 2024.

**Scope.** The model replays completed trips, because the trip distance is measured during the trip. It is not a pickup-time estimator. Everything runs on one laptop, and every service listens on 127.0.0.1 only.

The project began as a course template, and the starter notebook is credited below.

## Learning Objectives

By the end of this repository, you should be able to:

- Convert notebook experimentation into reusable training code.
- Automate retraining with GitHub Actions.
- Version training data and model artifacts with DVC and MLflow.
- Serve a trained model through an API.
- Monitor model behavior, data quality and operational metrics with an observability stack.

## Learning Path

| File / Folder | Description |
|---|---|
| [**Project Description**](project-description.md) | Assignment brief, deliverables, and suggested milestones. |
| [**01 - Train an ML Model**](01-train-ml-model.ipynb) | Supplied taxi training notebook to refactor into reusable Python code. |

### Additional Folders and Files

| File / Folder | Description |
|---|---|
| [**assets**](assets/) | Visual aids referenced in the repository. |
| [**pyproject.toml**](pyproject.toml) | Project configuration and dependencies. |
| [**uv.lock**](uv.lock) | Dependency lock file shared by the notebook and the project code. |

The starter notebook comes from [mle-monitoring-in-ml](https://github.com/neuefische/mle-monitoring-in-ml/blob/2a805a98f7d6cf2266b291c0984c98f93bc6d9d3/01-train-ml-model.ipynb).

## Project Flow

```mermaid
flowchart TD
    A["Training data"] --> B["DVC versioning"]
    B --> C["GitHub Actions training job"]
    C --> D["MLflow run tracking"]
    C --> E["Trained model artifact"]
    E --> F["Prediction API"]
    F --> G["Prometheus metrics"]
    F --> H["Evidently monitoring"]
    G --> I["Grafana dashboards"]
    H --> J["HTML drift report"]
```

## Local Services

Everything runs on this laptop, and every service listens on 127.0.0.1 only.

| Service | Local URL |
|---|---|
| Prediction API and Swagger UI | <http://127.0.0.1:8000/docs> |
| API metrics for Prometheus | <http://127.0.0.1:8000/metrics> |
| Prometheus targets | <http://127.0.0.1:9090/targets> |
| Grafana | <http://127.0.0.1:3000> |
| MLflow server (when started with `make mlflow-server`) | <http://127.0.0.1:5001> |

Grafana has no default login. Its admin password is read from the untracked `.env` (variable `GRAFANA_ADMIN_PASSWORD`, name only in `.env.example`) and the stack refuses to start without it.

## Prerequisites

- **Docker Desktop**: required for the monitoring stack (Prometheus and Grafana run in containers; the API runs on your machine). Follow the [installation instructions](https://docs.docker.com/get-docker/) if you do not have it yet. Make sure it is **installed and running** before `make monitoring-up`.

## Setup

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.13.5 or newer
and Python 3.13.17 or a newer 3.13 patch release, as defined in
[`.python-version`](.python-version).

Rebuild existing Docker images with `--pull --no-cache` after this update
to refresh their system certificates and dependencies.

### 1. Clone the Repository

```bash
git clone https://github.com/jolennd/mle-mlops-project.git
```

---

### 2. Move into the Project Folder and Install Dependencies

This project uses Python 3.13. The command below installs all dependencies and creates a virtual environment in `.venv/`.

```bash
cd mle-mlops-project
uv sync
```

The notebook and the project code share this environment. Do not create another environment.

---

### 3. Create the Environment File

Copy the template once:

```bash
cp .env.example .env
```

Keep the default local tracking URI for the taxi notebook.

> [!CAUTION]
> Never commit `.env`. It is git-ignored because environment files often hold secrets. Only `.env.example`, with placeholder or default values, belongs in the repository.

---

### 4. Open the Repository in VS Code

> [!NOTE]
> Make sure you open VS Code from the project root so it automatically detects the environment created by `uv sync`.

Launch VS Code in the project root folder:

```bash
code .
```

Then open [01-train-ml-model.ipynb](01-train-ml-model.ipynb) and select the Python environment created by `uv sync` as the kernel.

Run the notebook from the project root. Python commands use `uv run`, so the environment is selected automatically; no manual activation is needed.

## Prediction Service

A small local service predicts trip duration in minutes for completed trips.

> [!WARNING]
> This is a local service. It must never be exposed beyond this laptop. It has no login and binds only to 127.0.0.1 (`API_HOST` and `API_PORT` accept nothing else, see ADR 0010).

**Scope.** The service replays completed trips. `trip_distance` is the taximeter distance measured during the trip, so the service is not a pickup-time estimator.

**Before you start.** The model must be locked (`model_lock.json` holds the pinned hash) and the MLflow store must be reachable at startup (`MLFLOW_TRACKING_URI`). If the model fails verification, the service refuses to start.

**Run it.**

```bash
make serve
```

**Send a request** from a second terminal, using `sample-request.json`:

```bash
curl -s -X POST -H "Content-Type: application/json" -d @sample-request.json \
  http://127.0.0.1:8000/predict
```

A request holds 1 to 1000 trips. Each trip has `PULocationID` and `DOLocationID` (integers from 1 to 265) and `trip_distance` (miles, 0.1 to 100). Anything else returns 422.

**Response shape.**

```json
{
  "predictions": [8.4, 17.9],
  "model_alias": "production",
  "model_version": "1",
  "model_sha256": "<64 hex characters>"
}
```

`GET /health` returns a small status object. The interactive docs are at the address below.

http://127.0.0.1:8000/docs

## Retraining and Quality Gate

The workflow `.github/workflows/retrain.yml` retrains on the January file with `uv sync --locked`, logs the run to a runner-local MLflow store and fails unless the model RMSE is below the locked training-mean baseline. It runs on manual dispatch and on pull requests, with a read-only token and no secrets. It never promotes a model: pinning a model stays a manual, reviewed commit (ADR 0011).

## Monitoring

Prometheus scrapes the API, Grafana shows a dashboard provisioned from files, and an Evidently report compares January (reference) with February (current). The full guide, including the reading of the report, is in [docs/06-monitoring.md](docs/06-monitoring.md).

Set `GRAFANA_ADMIN_PASSWORD` in your `.env` once, then:

```bash
make serve               # terminal 1: the API
make monitoring-up       # Prometheus and Grafana in containers
curl -s -X POST -H "Content-Type: application/json" -d @sample-request.json \
  http://127.0.0.1:8000/predict
make monitoring-check    # Prometheus shows the API target as up
make drift-report        # writes reports/monitoring/drift_2024-01_vs_2024-02.html
make drift-shift-demo    # synthetic shifted batch: shows the report can see drift (git-ignored output)
make monitoring-down     # stop the containers
```

| Service | Port | Bound to |
|---|---|---|
| API | 8000 | 127.0.0.1 |
| Prometheus | 9090 | 127.0.0.1 |
| Grafana | 3000 | 127.0.0.1 |

**Security summary.**
- Every port is bound to 127.0.0.1. The API settings accept nothing else, and the compose file publishes the two container ports on 127.0.0.1 only.
- Container images are the official Prometheus and Grafana images, pinned by tag and digest, and updated through Dependabot with a 14 day cooldown.
- The containers drop all capabilities, mount their configuration read-only and never mount the Docker socket. Grafana's plugin installer is disabled, so it downloads no code at runtime.
- No secrets in the repository. The Grafana admin password lives only in the untracked `.env`, and a test scans the tracked files for secrets and local paths.
- Workflows run on push, pull request and manual dispatch only, never `pull_request_target`, with read-only permissions.
- `/metrics` has no login. This is acceptable only because the API listens on 127.0.0.1 (ADR 0012).

## References & Further Reading

- [DVC Pipelines](https://dvc.org/doc/user-guide/pipelines): Version training inputs and reproduce dependent stages.
- [MLflow Model Registry Workflows](https://mlflow.org/docs/latest/ml/model-registry/workflow/): Register models, manage versions, and assign aliases.
- [Evidently Reports](https://docs.evidentlyai.com/docs/library/report): Compare reference and current datasets and export reports.
- [Prometheus Overview](https://prometheus.io/docs/introduction/overview/): Understand metric scraping, time series, and PromQL queries.
- [Grafana Provisioning](https://grafana.com/docs/grafana/latest/administration/provisioning/): Load data sources and dashboards from version-controlled files.
