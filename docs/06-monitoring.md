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

## Synthetic shift check
`make drift-shift-demo` writes a report of the January reference against an artificially shifted February, to show that the report can detect drift when there is some. The shifted data is synthetic. It says nothing about real trips or about the accuracy of the model.

The shift, exactly as coded in `shift_current`:
- `trip_distance` is multiplied by 1.5 and capped at 100 miles, the API limit.
- Each row independently has a 30 percent chance, drawn with seed 42, of getting the most common January pickup zone. About 30 percent of the rows change overall, not exactly 30 percent.
- Drop-off zones and every other column are unchanged, so `DOLocationID` is the negative control.
- The shift is applied to the inputs, before the model predicts. The prediction column is the production model's output on the shifted inputs.

Result of the last run, with the real numbers from the report's own data:

| Column | Test | Score | Drift detected |
|---|---|---|---|
| `PULocationID` | Jensen-Shannon distance | 0.1797 | yes |
| `DOLocationID` | Jensen-Shannon distance | 0.0460 | no |
| `trip_distance` | Wasserstein distance (normed) | 0.5218 | yes |
| `prediction` | Wasserstein distance (normed) | 0.5085 | yes |

3 of 4 columns drifted, a drifted share of 0.75 against a limit of 0.5. The control run, the same code on the unshifted February, finds 0 drifted columns. `DOLocationID` keeps exactly its control score.

How to read it:
- It shows that the report and its thresholds can see a shift of this size. It is not evidence about real drift.
- The pickup zone score is the closest to the 0.1 threshold, so a smaller shift would most likely be missed there first.
- The HTML is git-ignored and is not committed. Its file name says synthetic, but the page itself carries no label, so do not share it as a real report.

## Limitations
- The 5xx panel can include failures that happen after a response has started, because the client may already have received the real status.
- The latency panels include the `/metrics` and `/health` requests, and they show gaps when there is no traffic.
- The model replays completed trips. It is not a pickup-time estimator.
- The service, the containers and the dashboard are for this laptop only. `/metrics` has no login and is acceptable only because the API listens on 127.0.0.1 (ADR 0012).
- Grafana's startup plugin installer is disabled by design, so Grafana runs only the plugins in its pinned image and downloads no code at runtime (ADR 0012).
- Prometheus scrapes `host.docker.internal:8000`. If `API_PORT` changes, change `monitoring/prometheus/prometheus.yml` too. This depends on the Docker runtime reaching the host loopback, which `make monitoring-check` verifies.

## Optional items
- **O1**, a drift report of a baseline batch against a deliberately shifted batch: done as a synthetic check, see "Synthetic shift check". It does not test real drift.
- **O2**, retraining triggered by drift: skipped by decision. It would need its own ADR first.
