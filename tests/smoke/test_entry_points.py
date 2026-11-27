"""Entry point smoke test: the package runs as `python -m taxi_mlops`."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]


def run_module(*args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    return subprocess.run(
        [sys.executable, "-m", "taxi_mlops", *args],
        capture_output=True,
        check=False,
        text=True,
        timeout=60,
        env=env,
        cwd=REPO_ROOT,
    )


def test_train_entry_point_runs():
    help_result = run_module("train", "--help")
    assert help_result.returncode == 0, help_result.stderr
    version_result = run_module("--version")
    assert version_result.returncode == 0, version_result.stderr
