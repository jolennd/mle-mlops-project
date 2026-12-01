# Prometheus and Grafana in containers, ports on 127.0.0.1 only. The API runs on the host (make serve).
# Needs GRAFANA_ADMIN_PASSWORD in .env (see .env.example).
# The password only applies when Grafana first creates its database in the grafana-data volume.
# To change it later, remove the volume: docker compose -f monitoring/docker-compose.yaml --env-file .env down -v
# This is safe because the dashboard is provisioned from files; it also clears the Prometheus history.
COMPOSE_MONITORING = docker compose -f monitoring/docker-compose.yaml --env-file .env

.PHONY: monitoring-up monitoring-down monitoring-config monitoring-check drift-report drift-shift-demo
monitoring-up:
	@test -f .env || { echo "create .env first, see .env.example" >&2; exit 2; }
	$(COMPOSE_MONITORING) up -d
monitoring-down:
	@test -f .env || { echo "create .env first, see .env.example" >&2; exit 2; }
	$(COMPOSE_MONITORING) down
# Validates the file and the variables without printing the resolved values.
monitoring-config:
	@test -f .env || { echo "create .env first, see .env.example" >&2; exit 2; }
	$(COMPOSE_MONITORING) config --quiet
# Checks that Prometheus shows the API target as up. Needs make serve and make monitoring-up first.
# Not part of validate-gates.
monitoring-check:
	uv run pytest tests/integration/test_monitoring_stack.py -m docker
# Writes the HTML drift report, January against February. Needs the saved model and both data files.
# Not part of validate-gates.
drift-report:
	uv run python -m taxi_mlops drift-report
# Writes a drift report on an artificially shifted February batch (synthetic), to show the
# report can see drift. The HTML is git-ignored. Needs the saved model and both data files.
drift-shift-demo:
	uv run python -m taxi_mlops drift-shift-demo
