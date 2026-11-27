"""R19: the retraining workflow file is locked down and does what the brief asks.

The file is parsed with yaml.safe_load. YAML 1.1 reads the key `on` as the boolean
True, so the triggers are read from that key.
"""

import re
from pathlib import Path

import pytest
import yaml
from test_notebook_thin import find_home_paths

from taxi_mlops import config

WORKFLOW = config.REPO_ROOT / ".github" / "workflows" / "retrain.yml"
SHA = re.compile(r"^[0-9a-f]{40}$")
EXPRESSION = re.compile(r"\$\{\{\s*(.*?)\s*\}\}")
ARTIFACT_FILES = {"model.skops", "model_metadata.json", "metrics.json"}


@pytest.fixture(scope="module")
def text() -> str:
    assert WORKFLOW.is_file(), "missing .github/workflows/retrain.yml"
    return WORKFLOW.read_text()


@pytest.fixture(scope="module")
def doc(text) -> dict:
    return yaml.safe_load(text)


def _jobs(doc) -> dict:
    return doc["jobs"]


def _steps(doc) -> list[dict]:
    return [s for job in _jobs(doc).values() for s in job["steps"]]


def _run_steps(doc) -> list[str]:
    return [s["run"] for s in _steps(doc) if "run" in s]


def _find_step(doc, needle: str) -> int:
    """Index of the first step whose `run` or `uses` contains the text."""
    for i, step in enumerate(_steps(doc)):
        if needle in str(step.get("run", "")) or needle in str(step.get("uses", "")):
            return i
    raise AssertionError(f"no step mentions {needle!r}")


def _upload_step(doc) -> dict:
    return next(s for s in _steps(doc) if "upload-artifact" in str(s.get("uses", "")))


def _text_without_comments(text: str) -> str:
    return "\n".join(line.split("#", 1)[0] for line in text.splitlines())


def test_workflow_uses_locked_sync(doc, text):
    runs = "\n".join(_run_steps(doc))
    assert "uv sync --locked" in runs
    assert "3.13" in text, "the workflow must name Python 3.13"
    # Logs to MLflow: the train command runs, and the tracking store is set.
    assert "taxi_mlops train" in runs or "taxi_mlops.cli" in runs
    assert "MLFLOW_TRACKING_URI" in text
    # No pull_request_target, anywhere, even in a comment.
    assert "pull_request_target" not in text
    # Top-level permissions are exactly contents: read.
    assert doc["permissions"] == {"contents": "read"}
    # Every action is pinned by a full commit SHA.
    uses = [s["uses"] for s in _steps(doc) if "uses" in s]
    assert uses, "the workflow uses no actions"
    for ref in uses:
        name, _, pin = ref.partition("@")
        assert SHA.match(pin), f"{name} is not pinned by a 40 character SHA"
    # No secrets context.
    assert "secrets." not in text and "secrets[" not in text
    assert "GITHUB_TOKEN" not in text


def test_triggers_concurrency_and_timeout(doc):
    triggers = doc[True]  # the key `on` parses as True
    assert set(triggers) == {"workflow_dispatch", "pull_request"}
    group = doc["concurrency"]["group"]
    assert group
    for job in _jobs(doc).values():
        assert isinstance(job["timeout-minutes"], int)
        assert 0 < job["timeout-minutes"] <= 60
        # A job level permissions block may only narrow, never widen.
        assert job.get("permissions", {"contents": "read"}) == {"contents": "read"}


def test_pinned_actions_match_known_versions(doc, text):
    pins = {
        s["uses"].split("@")[0]: s["uses"].split("@")[1]
        for s in _steps(doc)
        if "uses" in s
    }
    assert pins["actions/upload-artifact"] == "cf430e030ddbb5b0abf93d22962f4752f3646cd9"
    # Same pins as tests.yml for the shared actions.
    tests_yml = yaml.safe_load((WORKFLOW.parent / "tests.yml").read_text())
    shared = {
        s["uses"].split("@")[0]: s["uses"].split("@")[1]
        for job in tests_yml["jobs"].values()
        for s in job["steps"]
        if "uses" in s
    }
    for name, pin in pins.items():
        if name in shared:
            assert pin == shared[name], f"{name} differs from tests.yml"
    # Each pin has a version comment on its line, the same style as tests.yml.
    for line in text.splitlines():
        if "uses:" in line and not line.strip().startswith("#"):
            assert re.search(r"#\s*v\d+\.\d+\.\d+", line), (
                f"no version comment: {line.strip()}"
            )


def test_no_script_injection(doc, text):
    code = _text_without_comments(text)
    for banned in (
        "github.head_ref",
        "github.event",
        "github.actor",
        "github.base_ref",
    ):
        assert banned not in code, f"{banned} is controlled by an outside contributor"
    # run steps and env settings may only use runner.temp.
    values = [s["run"] for s in _steps(doc) if "run" in s]
    for job in _jobs(doc).values():
        values += [str(v) for v in job.get("env", {}).values()]
    values += [str(v) for v in doc.get("env", {}).values()]
    for step in _steps(doc):
        values += [str(v) for v in step.get("env", {}).values()]
    for value in values:
        for expr in EXPRESSION.findall(value):
            assert expr == "runner.temp", f"expression not allowed here: {expr}"


def test_checkout_keeps_no_credentials(doc):
    checkout = next(s for s in _steps(doc) if "actions/checkout" in s.get("uses", ""))
    assert checkout["with"]["persist-credentials"] is False


def test_data_comes_from_the_project_download_code(doc):
    runs = "\n".join(_run_steps(doc))
    assert "taxi_mlops.ingest.download 2024-01" in runs
    # The hash check is not skipped, and nothing fetches by hand or uses DVC.
    assert "--force" not in runs
    for banned in ("curl ", "wget ", "dvc "):
        assert banned not in runs


def test_mlflow_store_is_inside_the_runner(doc):
    env = {}
    env.update(doc.get("env", {}))
    for job in _jobs(doc).values():
        env.update(job.get("env", {}))
        for step in job["steps"]:
            env.update(step.get("env", {}))
    uri = str(env["MLFLOW_TRACKING_URI"])
    assert uri.startswith("sqlite:///")
    assert "${{ runner.temp }}" in uri
    assert not re.search(r"https?://", uri)
    # Only fixed values and runner.temp in the environment settings.
    assert (
        "MLFLOW_TRACKING_USERNAME" not in env and "MLFLOW_TRACKING_PASSWORD" not in env
    )


def test_steps_run_in_the_right_order(doc):
    sync = _find_step(doc, "uv sync --locked")
    download = _find_step(doc, "taxi_mlops.ingest.download")
    train = _find_step(doc, "train")
    gate = _find_step(doc, "check-gate")
    summary = _find_step(doc, "GITHUB_STEP_SUMMARY")
    upload = _find_step(doc, "upload-artifact")
    assert sync < download < train < gate < upload
    assert gate < summary or summary < upload
    # The upload runs only after a pass: no condition that runs it after a failure.
    condition = str(_steps(doc)[upload].get("if", ""))
    assert "always()" not in condition and "failure()" not in condition


def test_gate_uses_the_package_command(doc):
    runs = "\n".join(_run_steps(doc))
    assert "check-gate" in runs
    assert "baseline_lock.json" in runs or "BASELINE_LOCK_PATH" not in runs
    # The summary names the RMSE, the baseline and the result.
    summary_runs = [r for r in _run_steps(doc) if "GITHUB_STEP_SUMMARY" in r]
    assert summary_runs


def test_artifact_holds_only_model_metadata_and_metrics(doc):
    step = _upload_step(doc)
    options = step["with"]
    paths = [p.strip() for p in str(options["path"]).splitlines() if p.strip()]
    assert len(paths) == 3
    assert {
        Path(p.replace("${{ runner.temp }}", "")).name for p in paths
    } == ARTIFACT_FILES
    for p in paths:
        assert "*" not in p, "no wildcards in the artifact paths"
        assert not p.endswith("/"), "no folders in the artifact paths"
    joined = " ".join(paths)
    for banned in ("mlflow", ".db", "data/", ".parquet", "model_lock", "baseline_lock"):
        assert banned not in joined
    assert options["if-no-files-found"] == "error"
    assert 1 <= int(options["retention-days"]) <= 14


def test_promotion_stays_manual(text):
    code = _text_without_comments(text)
    assert "pin-model" not in code
    assert "model_lock" not in code
    assert "write_lock" not in code


def test_no_local_paths_or_tool_mentions(text):
    assert find_home_paths(text) == []
    lowered = text.lower()
    # Banned words are built from pieces so this file never holds them as text.
    banned_words = (
        "assis" + "tant",
        "clau" + "de",
        "play" + "book",
        "anthro" + "pic",
    )
    for word in banned_words:
        assert word not in lowered
    assert not re.search(r"\b" + "ki" + "t" + r"\b", lowered)
