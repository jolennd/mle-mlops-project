"""The running monitoring stack scrapes the API. Needs Docker and `make monitoring-up`.

The test starts nothing, reads no settings file and uses no credentials: it only
asks Prometheus on loopback for its targets.
"""

import json
import os
import urllib.error
import urllib.request

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.docker]

HOST = "127.0.0.1"
TARGET_SUFFIX = "host.docker.internal:8000/metrics"


def test_prometheus_scrapes_api():
    port = os.environ.get("PROMETHEUS_PORT", "9090")
    url = f"http://{HOST}:{port}/api/v1/targets"

    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            payload = json.load(response)
    except (urllib.error.URLError, OSError) as error:
        pytest.fail(
            f"Prometheus is not reachable on {HOST}:{port}: {error.__class__.__name__}"
        )

    targets = payload["data"]["activeTargets"]
    api = [t for t in targets if t["scrapeUrl"].endswith(TARGET_SUFFIX)]

    assert len(api) == 1, f"expected one API target, found {len(api)}"
    assert api[0]["health"] == "up", api[0].get("lastError", "")
