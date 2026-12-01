"""R23: the monitoring compose file binds to loopback only and is locked down.

The file is parsed with yaml.safe_load. Prometheus and Grafana run in containers;
the API keeps running on the host.
"""

import re

import pytest
import yaml

from taxi_mlops import config

COMPOSE = config.REPO_ROOT / "monitoring" / "docker-compose.yaml"
ENV_EXAMPLE = config.REPO_ROOT / ".env.example"

PASSWORD_VAR = "GRAFANA_ADMIN_PASSWORD"
IMAGES = {"prometheus": "prom/prometheus", "grafana": "grafana/grafana"}
PINNED = re.compile(
    r"^(?P<name>[a-z0-9][a-z0-9._/-]*):(?P<tag>[A-Za-z0-9][A-Za-z0-9._-]*)"
    r"@sha256:[0-9a-f]{64}$"
)
REQUIRED_VAR = re.compile(r"^\$\{" + PASSWORD_VAR + r":\?[^}]*\}$")
NO_NEW_PRIVILEGES = {
    "no-new-privileges",
    "no-new-privileges:true",
    "no-new-privileges=true",
}
SOCKET_NAME = "docker" + ".sock"


def bad_ports(service: dict) -> list[str]:
    """Published ports that do not bind to 127.0.0.1, and host networking."""
    bad = []
    for port in service.get("ports", []):
        if isinstance(port, dict):
            if port.get("host_ip") != "127.0.0.1":
                bad.append(str(port))
        elif not str(port).startswith("127.0.0.1:"):
            bad.append(str(port))
    if service.get("network_mode") == "host":
        bad.append("network_mode: host")
    return bad


def image_is_pinned(image: str) -> bool:
    match = PINNED.match(image)
    return match is not None and match["tag"] != "latest"


def environment(service: dict) -> dict[str, str]:
    env = service.get("environment", {})
    if isinstance(env, list):
        pairs = (str(item).partition("=") for item in env)
        return {key: value for key, _, value in pairs}
    return {key: "" if value is None else str(value) for key, value in env.items()}


def volume_sources(service: dict) -> list[str]:
    sources = []
    for volume in service.get("volumes", []):
        if isinstance(volume, dict):
            sources.append(str(volume.get("source", "")))
        else:
            sources.append(str(volume).split(":")[0])
    return sources


def writable_bind_mounts(service: dict) -> list[str]:
    """Bind mounts (host paths) that are not read-only. Named volumes are not bind mounts."""
    bad = []
    for volume in service.get("volumes", []):
        if isinstance(volume, dict):
            if volume.get("type") == "bind" and not volume.get("read_only"):
                bad.append(str(volume.get("source")))
            continue
        parts = str(volume).split(":")
        if parts[0].startswith((".", "/", "~")):
            modes = parts[2].split(",") if len(parts) > 2 else []
            if "ro" not in modes:
                bad.append(parts[0])
    return bad


def password_is_required(value: str) -> bool:
    return REQUIRED_VAR.match(value) is not None


def is_false(value: str) -> bool:
    return str(value).strip().lower() == "false"


@pytest.fixture(scope="module")
def compose() -> dict:
    assert COMPOSE.is_file(), "missing monitoring/docker-compose.yaml"
    return yaml.safe_load(COMPOSE.read_text())


@pytest.fixture(scope="module")
def services(compose) -> dict:
    return compose["services"]


def test_only_prometheus_and_grafana_are_declared(services):
    assert set(services) == set(IMAGES)


def test_ports_bind_loopback_only(services):
    for name, service in services.items():
        assert service.get("ports"), f"{name} publishes no port"
        assert bad_ports(service) == [], name


def test_images_are_official_and_pinned_by_tag_and_digest(services):
    for name, expected in IMAGES.items():
        image = services[name]["image"]
        assert image_is_pinned(image), f"{name}: {image}"
        assert PINNED.match(image)["name"] == expected


def test_grafana_password_is_required_from_the_environment(services):
    env = environment(services["grafana"])
    assert password_is_required(env.get("GF_SECURITY_ADMIN_PASSWORD", ""))
    for name, service in services.items():
        for key, value in environment(service).items():
            if "PASSWORD" in key.upper() and key != "GF_SECURITY_ADMIN_PASSWORD":
                assert password_is_required(value), f"{name}: {key}"


def test_grafana_anonymous_access_signup_and_analytics_are_off(services):
    env = environment(services["grafana"])
    assert is_false(env.get("GF_AUTH_ANONYMOUS_ENABLED", "true"))
    assert is_false(env.get("GF_USERS_ALLOW_SIGN_UP", "true"))
    assert is_false(env.get("GF_ANALYTICS_REPORTING_ENABLED", "true"))


def test_no_docker_socket_and_nothing_privileged(services):
    for name, service in services.items():
        assert not any(SOCKET_NAME in s for s in volume_sources(service)), name
        assert service.get("privileged", False) is False, name
        assert not service.get("cap_add"), name


def test_services_drop_capabilities_and_block_new_privileges(services):
    for name, service in services.items():
        assert "ALL" in service.get("cap_drop", []), name
        assert NO_NEW_PRIVILEGES & set(service.get("security_opt", [])), name


def test_config_mounts_are_read_only(services):
    for name, service in services.items():
        assert writable_bind_mounts(service) == [], name


def test_env_example_names_the_password_variable_without_a_value():
    lines = ENV_EXAMPLE.read_text().splitlines()
    matches = [line for line in lines if line.startswith(PASSWORD_VAR + "=")]
    assert len(matches) == 1
    assert matches[0].partition("=")[2].strip() == ""


def test_guards_reject_unsafe_settings():
    for ports in (["3000:3000"], ["0.0.0.0:3000:3000"], [3000], [{"target": 3000}]):
        assert bad_ports({"ports": ports}), ports
    assert bad_ports({"ports": ["127.0.0.1:3000:3000"], "network_mode": "host"})
    assert bad_ports({"ports": [{"target": 3000, "host_ip": "0.0.0.0"}]})
    assert not bad_ports({"ports": ["127.0.0.1:3000:3000"]})
    assert not bad_ports({"ports": [{"target": 3000, "host_ip": "127.0.0.1"}]})

    digest = "a" * 64
    assert image_is_pinned(f"grafana/grafana:1.2.3@sha256:{digest}")
    for image in (
        "grafana/grafana:1.2.3",
        "grafana/grafana:latest",
        f"grafana/grafana:latest@sha256:{digest}",
        f"grafana/grafana@sha256:{digest}",
        "grafana/grafana:1.2.3@sha256:" + "a" * 63,
    ):
        assert not image_is_pinned(image), image

    assert password_is_required("${" + PASSWORD_VAR + ":?set it in .env}")
    for value in (
        "${" + PASSWORD_VAR + ":-fallback}",
        "${" + PASSWORD_VAR + "}",
        "${" + PASSWORD_VAR + "?unset}",
        "literal-value",
        "",
    ):
        assert not password_is_required(value), value

    assert writable_bind_mounts({"volumes": ["./conf:/etc/conf"]})
    assert writable_bind_mounts({"volumes": [{"type": "bind", "source": "./c"}]})
    assert not writable_bind_mounts({"volumes": ["./conf:/etc/conf:ro"]})
    assert not writable_bind_mounts({"volumes": ["data:/var/lib/data"]})
    assert any(
        SOCKET_NAME in s
        for s in volume_sources({"volumes": ["/var/run/" + SOCKET_NAME + ":/x:ro"]})
    )
    assert is_false("false") and is_false("False") and not is_false("true")


def plugin_installer_disabled(service: dict) -> bool:
    value = environment(service).get("GF_PLUGINS_PREINSTALL_DISABLED", "")
    return str(value).strip().lower() == "true"


def test_grafana_startup_plugin_installer_is_disabled(services):
    # The helper reads both environment forms and both value types.
    assert plugin_installer_disabled(
        {"environment": {"GF_PLUGINS_PREINSTALL_DISABLED": "true"}}
    )
    assert plugin_installer_disabled(
        {"environment": {"GF_PLUGINS_PREINSTALL_DISABLED": True}}
    )
    assert plugin_installer_disabled(
        {"environment": ["GF_PLUGINS_PREINSTALL_DISABLED=true"]}
    )
    # It rejects a missing or enabled setting, so the check cannot pass vacuously.
    assert not plugin_installer_disabled({"environment": {"GF_LOG_MODE": "console"}})
    assert not plugin_installer_disabled({})
    assert not plugin_installer_disabled(
        {"environment": {"GF_PLUGINS_PREINSTALL_DISABLED": "false"}}
    )
    assert not plugin_installer_disabled(
        {"environment": ["GF_PLUGINS_PREINSTALL_DISABLED=false"]}
    )

    assert plugin_installer_disabled(services["grafana"])
