"""R21: the Grafana dashboard and its datasource are provisioned from committed files."""

import json
import re

import pytest
import yaml

from taxi_mlops import config
from taxi_mlops.api.metrics import Metrics

MONITORING = config.REPO_ROOT / "monitoring"
COMPOSE = MONITORING / "docker-compose.yaml"
DASHBOARD = MONITORING / "grafana" / "dashboards" / "taxi-api.json"
DATASOURCE = MONITORING / "grafana" / "provisioning" / "datasources" / "prometheus.yaml"
PROVIDER = MONITORING / "grafana" / "provisioning" / "dashboards" / "provider.yaml"

PROMETHEUS_URL = "http://prometheus:9090"
PROVISIONING_TARGET = "/etc/grafana/provisioning"
CREDENTIAL_KEYS = {
    "secureJsonData",
    "secureJsonFields",
    "basicAuthUser",
    "basicAuthPassword",
    "user",
    "password",
    "withCredentials",
}
PROMQL_WORDS = {
    "rate",
    "irate",
    "increase",
    "sum",
    "avg",
    "max",
    "min",
    "count",
    "by",
    "without",
    "on",
    "ignoring",
    "histogram_quantile",
    "clamp_min",
    "clamp_max",
    "label_replace",
    "vector",
    "or",
    "and",
    "unless",
    "bool",
    "offset",
}


def exported_series() -> dict[str, str]:
    """Series names the API exposes, derived from the metrics the code defines."""
    series = {}
    for family in Metrics().registry.collect():
        if family.type == "counter":
            series[family.name + "_total"] = "counter"
        elif family.type == "histogram":
            for suffix in ("_bucket", "_sum", "_count"):
                series[family.name + suffix] = "histogram"
    return series


def series_ending(suffix: str) -> str:
    matches = [name for name in exported_series() if name.endswith(suffix)]
    assert len(matches) == 1, (suffix, matches)
    return matches[0]


def metric_names(expression: str) -> set[str]:
    """Metric names in a PromQL expression: what is left after removing syntax."""
    text = re.sub(r"\$\w+", " ", expression)
    text = re.sub(r"\{[^}]*\}", " ", text)
    text = re.sub(r"\[[^\]]*\]", " ", text)
    text = re.sub(r'"[^"]*"', " ", text)
    text = re.sub(r"\b(?:by|without)\s*\([^)]*\)", " ", text)
    words = set(re.findall(r"[A-Za-z_:][A-Za-z0-9_:]*", text))
    return words - PROMQL_WORDS


def by_labels(expression: str) -> set[str]:
    labels = set()
    for group in re.findall(r"\bby\s*\(([^)]*)\)", expression):
        labels |= {label.strip() for label in group.split(",") if label.strip()}
    return labels


def walk_panels(panels: list[dict]) -> list[dict]:
    flat = []
    for panel in panels:
        flat.append(panel)
        flat.extend(walk_panels(panel.get("panels", [])))
    return flat


def expressions(panel: dict) -> list[str]:
    return [t["expr"] for t in panel.get("targets", []) if "expr" in t]


def find_keys(node, keys: set[str]) -> list[str]:
    found = []
    if isinstance(node, dict):
        for key, value in node.items():
            if key in keys and value not in (None, False, "", [], {}):
                found.append(key)
            found.extend(find_keys(value, keys))
    elif isinstance(node, list):
        for item in node:
            found.extend(find_keys(item, keys))
    return found


@pytest.fixture(scope="module")
def dashboard() -> dict:
    assert DASHBOARD.is_file(), "missing monitoring/grafana/dashboards/taxi-api.json"
    return json.loads(DASHBOARD.read_text())


@pytest.fixture(scope="module")
def panels(dashboard) -> list[dict]:
    return walk_panels(dashboard["panels"])


@pytest.fixture(scope="module")
def datasource() -> dict:
    assert DATASOURCE.is_file(), "missing the provisioned datasource file"
    sources = yaml.safe_load(DATASOURCE.read_text())["datasources"]
    assert len(sources) == 1
    return sources[0]


def test_dashboard_has_panel(dashboard, panels):
    requests = series_ending("requests_total")
    errors = series_ending("errors_total")
    duration = series_ending("request_duration_seconds_bucket")
    predictions = series_ending("prediction_minutes_bucket")

    assert dashboard["title"] and dashboard["uid"]

    def has(metric, predicate):
        return any(
            metric in metric_names(e) and predicate(e)
            for p in panels
            for e in expressions(p)
        )

    assert has(requests, lambda e: "rate" in e and "route" in by_labels(e))
    assert has(errors, lambda e: "rate" in e and "kind" in by_labels(e))
    for quantile in ("0.5", "0.95"):
        assert has(
            duration,
            lambda e, q=quantile: re.search(
                r"histogram_quantile\(\s*" + re.escape(q) + r"\b", e
            ),
        ), quantile
    assert has(predictions, lambda e: "le" in by_labels(e) or "_bucket" in e)

    texts = [p for p in panels if p.get("type") == "text"]
    assert any(
        "historical replay" in p.get("options", {}).get("content", "").lower()
        for p in texts
    )


def test_dashboard_queries_use_exported_metric_names(panels):
    exported = set(exported_series())
    used = set()
    for panel in panels:
        for expression in expressions(panel):
            used |= metric_names(expression)

    assert used, "no panel has a query"
    assert used <= exported, sorted(used - exported)


def test_panels_use_the_provisioned_datasource(panels, datasource):
    queried = [p for p in panels if expressions(p)]
    assert queried
    for panel in queried:
        assert panel["datasource"]["uid"] == datasource["uid"], panel.get("title")


def test_datasource_provisioned_without_credentials(datasource):
    assert datasource["type"] == "prometheus"
    assert datasource["url"] == PROMETHEUS_URL
    assert datasource["uid"] and "$" not in datasource["uid"]
    assert not datasource.get("basicAuth")
    assert find_keys(datasource, CREDENTIAL_KEYS) == []
    assert "secureJsonData" not in DATASOURCE.read_text()


def test_provider_path_matches_mount():
    assert PROVIDER.is_file(), "missing the dashboard provider file"
    provider = yaml.safe_load(PROVIDER.read_text())["providers"][0]
    path = provider["options"]["path"]

    grafana = yaml.safe_load(COMPOSE.read_text())["services"]["grafana"]
    mounts = {}
    for volume in grafana["volumes"]:
        parts = str(volume).split(":")
        if len(parts) >= 2 and parts[0].startswith("."):
            mounts[parts[0].rstrip("/")] = (parts[1], "ro" in parts[2:])

    dashboards = mounts.get("./grafana/dashboards")
    provisioning = mounts.get("./grafana/provisioning")
    assert dashboards, "the dashboards folder is not mounted"
    assert provisioning, "the provisioning folder is not mounted"
    assert dashboards == (path, True)
    assert provisioning == (PROVISIONING_TARGET, True)


def test_query_parser_finds_names_and_ignores_syntax():
    expression = (
        "histogram_quantile(0.95, sum by (le, route) "
        '(rate(some_metric_bucket{route="/x"}[$__rate_interval])))'
    )
    assert metric_names(expression) == {"some_metric_bucket"}
    assert by_labels(expression) == {"le", "route"}
    assert metric_names("sum(rate(a_total[5m])) / sum(rate(b_total[5m]))") == {
        "a_total",
        "b_total",
    }
