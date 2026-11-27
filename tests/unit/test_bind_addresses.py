"""Every port binds to loopback only, from settings, with no wildcard address."""

import importlib
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
LOOPBACK = {"127.0.0.1", "::1"}


@pytest.fixture
def reload_config(monkeypatch):
    """Reload taxi_mlops.config under an environment, restoring it afterward."""
    from taxi_mlops import config

    def apply(**env):
        for key in ("API_HOST", "API_PORT"):
            monkeypatch.delenv(key, raising=False)
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        return importlib.reload(config)

    yield apply
    monkeypatch.undo()
    importlib.reload(sys.modules["taxi_mlops.config"])


@pytest.mark.parametrize("host", ["127.0.0.1", "::1"])
def test_loopback_hosts_accepted(host):
    from taxi_mlops import config

    assert config.validate_loopback_host(host) == host


@pytest.mark.parametrize(
    "host",
    ["localhost", "0.0.0.0", "", "::", "192.168.1.5", " 127.0.0.1"],
)
def test_other_hosts_refused(host):
    from taxi_mlops import config

    with pytest.raises(ValueError):
        config.validate_loopback_host(host)


def test_all_ports_loopback(reload_config, monkeypatch):
    # Environment with a wildcard host is refused when settings load.
    with pytest.raises(ValueError):
        reload_config(API_HOST="0.0.0.0")

    # Bad ports are refused.
    for bad in ("0", "65536", "-1", "abc", "80.5"):
        with pytest.raises(ValueError):
            reload_config(API_PORT=bad)

    # Defaults when unset.
    cfg = reload_config()
    assert cfg.API_HOST == "127.0.0.1"
    assert cfg.API_PORT == 8000

    # The runner hands the settings to uvicorn and nothing else as host.
    import uvicorn

    from taxi_mlops.api import serve

    calls = []
    monkeypatch.setattr(
        uvicorn, "run", lambda *args, **kwargs: calls.append((args, kwargs))
    )
    serve.run()

    assert len(calls) == 1
    kwargs = calls[0][1]
    assert kwargs["host"] == cfg.API_HOST
    assert kwargs["port"] == cfg.API_PORT
    assert kwargs["host"] in LOOPBACK


def test_serve_fragment_is_loopback_only():
    fragment = REPO_ROOT / "make" / "serve.mk"
    assert fragment.is_file(), "make/serve.mk is missing"
    text = fragment.read_text()

    assert "0.0.0.0" not in text
    assert any(line.startswith("serve:") for line in text.splitlines())
    assert "-include make/serve.mk" in (REPO_ROOT / "Makefile").read_text()


def test_no_wildcard_address_in_source_or_make():
    offenders = []
    for folder in ("src", "make"):
        for path in (REPO_ROOT / folder).rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if path.suffix in {".pyc", ".parquet", ".skops"}:
                continue
            try:
                content = path.read_text()
            except UnicodeDecodeError:
                continue
            if "0.0.0.0" in content:
                offenders.append(str(path.relative_to(REPO_ROOT)))

    assert offenders == []
