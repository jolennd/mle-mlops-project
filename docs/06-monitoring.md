# Monitoring
Everything here runs on one laptop, and every service listens on 127.0.0.1 only. The model is a historical replay of completed trips (`trip_distance` is measured during the trip), not a pickup-time estimator. Decisions are in ADR 0010 (API settings) and ADR 0012 (monitoring services).

## What is monitored and how
- **Prometheus metrics.** The API exposes `GET /metrics` on its own port. The series are `taxi_api_requests_total` (method, route template, status class), `taxi_api_request_duration_seconds` (histogram by route), `taxi_api_errors_total` (route and kind: validation, client error, server error) and `taxi_api_prediction_minutes` (histogram of predicted durations). Labels come from small fixed sets: the matched route template or `unmatched`, `GET`, `POST` or `OTHER`, and the status class. No label carries a client address, request field, zone or distance.
- **Grafana dashboard.** "Taxi trip duration API" is provisioned from files in `monitoring/grafana`: request rate by route, error rate by kind, p50 and p95 latency, the distribution of predicted durations, and a text panel stating the replay scope. The Prometheus data source is provisioned from a file too. Nothing is configured by hand.
- **Evidently drift report.** `make drift-report` compares January 2024 (reference) with February 2024 (current) for `PULocationID`, `DOLocationID`, `trip_distance` and the model's prediction. Predictions come from the production model after its hash check. The report is one HTML file at `reports/monitoring/drift_2024-01_vs_2024-02.html`.

## Run it locally
Docker must be running. Prometheus and Grafana run in containers; the API runs on the host. Put `GRAFANA_ADMIN_PASSWORD` in your untracked `.env` first. There is no default password and no anonymous access.

| Step | Command |
|---|---|
| 1. Start the API (terminal 1) | `make serve` |
| 2. Start Prometheus and Grafana | `make monitoring-up` |
| 3. Send a request | `curl -s -X POST -H "Content-Type: application/json" -d @sample-request.json http://127.0.0.1:8000/predict` |
| 4. Check that Prometheus scrapes the API (wait about 20 seconds) | `make monitoring-check` |
| 5. Write the drift report | `make drift-report` |
| 6. Stop the containers | `make monitoring-down` |

| Service | Address |
|---|---|
| API, `/docs` and `/metrics` | http://127.0.0.1:8000 |
| Prometheus | http://127.0.0.1:9090 |
| Grafana (user `admin`, password from `.env`) | http://127.0.0.1:3000 |

`make monitoring-config` validates the compose file without printing the password. Removing the containers' volumes (`docker compose -f monitoring/docker-compose.yaml --env-file .env down -v`) resets Grafana and clears the Prometheus history.

## January versus February
Reference: 52386 cleaned January trips. Current: 49545 cleaned February trips. Evidently 0.7.23 ran its default drift tests with a threshold of 0.1 on each column.

| Column | Test | Score | Drift detected |
|---|---|---|---|
| `PULocationID` | Jensen-Shannon distance | 0.0496 | no |
| `DOLocationID` | Jensen-Shannon distance | 0.0460 | no |
| `trip_distance` | Wasserstein distance (normed) | 0.0137 | no |
| `prediction` | Wasserstein distance (normed) | 0.0096 | no |

Evidently counted 0 drifted columns out of 4 (drifted share 0.0, against a limit of 0.5). The scores come from the report's own data, rebuilt in memory with the same inputs and code, not read off the page.

How to read it:
- **No column drifted.** All four scores are below the 0.1 threshold, so February looks like January in pickup zones, drop-off zones, trip distance and predicted duration. Nothing here argues for retraining.
- **January predictions are in-sample.** January is the training month, so the model has seen those trips. The reading therefore rests mainly on the inputs and on the shift of February predictions against January, and it says nothing about prediction error.
- **Scope.** The report has no labels, one month pair, and no alerting. It shows that the inputs and outputs look alike, not that the model is accurate on February.

## Limitations
- The 5xx panel can include failures that happen after a response has started, because the client may already have received the real status.
- The latency panels include the `/metrics` and `/health` requests, and they show gaps when there is no traffic.
- The model replays completed trips. It is not a pickup-time estimator.
- The service, the containers and the dashboard are for this laptop only. `/metrics` has no login and is acceptable only because the API listens on 127.0.0.1 (ADR 0012).
- Grafana's startup plugin installer is disabled by design, so Grafana runs only the plugins in its pinned image and downloads no code at runtime (ADR 0012).
- Prometheus scrapes `host.docker.internal:8000`. If `API_PORT` changes, change `monitoring/prometheus/prometheus.yml` too. This depends on the Docker runtime reaching the host loopback, which `make monitoring-check` verifies.

## Not built
- **O1**, a drift report of a baseline batch against a deliberately shifted batch: not started.
- **O2**, retraining triggered by drift: skipped by decision. It would need its own ADR first.
