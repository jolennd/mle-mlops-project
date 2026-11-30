"""R25: tracked files hold no local paths, attribution lines or private folder references.

A small scanner runs over the text of every tracked text file. Secrets are checked in
test_no_secrets.py, not here. Every forbidden string is built from pieces, so this file
never holds one whole.
"""

import re
from pathlib import Path

import yaml
from test_no_secrets import readable_text, tracked_files
from test_notebook_thin import find_home_paths

from taxi_mlops import config

# Forbidden strings, built from pieces.
PRIVATE_FOLDER = "pri" + "vate/"
LOCAL_TOOL_FOLDER = "." + "cla" + "ude/"
LOCAL_INSTRUCTIONS = "CLA" + "UDE" + ".md"
TRUSTED_TRIGGER_RISK = "pull_request_" + "target"

TEXT_RULES = {
    "attribution trailer": re.compile(r"(?im)^\s*co-" + "authored" + r"-by\s*:"),
    "generated-with line": re.compile(r"(?im)^\W*gene" + r"rated with\b"),
    "private folder": re.compile(r"(?<![\w/.-])" + re.escape(PRIVATE_FOLDER)),
    "local tool folder": re.compile(r"(?<![\w])" + re.escape(LOCAL_TOOL_FOLDER)),
    "local instructions file": re.compile(re.escape(LOCAL_INSTRUCTIONS)),
}


def is_workflow(path: str) -> bool:
    return ".github/workflows/" in path and path.endswith((".yml", ".yaml"))


def workflow_triggers(text: str) -> set[str]:
    """Event names of a workflow. YAML 1.1 reads the key `on` as the boolean True."""
    document = yaml.safe_load(text) or {}
    triggers = document.get("on", document.get(True, {}))
    if isinstance(triggers, str):
        return {triggers}
    return set(triggers)


def scan_text(text: str, path: str = "") -> list[str]:
    """Names of the rules the text breaks. A workflow is also checked for its triggers."""
    found = []
    if find_home_paths(text):
        found.append("home path")
    found.extend(name for name, pattern in TEXT_RULES.items() if pattern.search(text))
    if is_workflow(path) and TRUSTED_TRIGGER_RISK in workflow_triggers(text):
        found.append("risky workflow trigger")
    return found


def scan_path(path: str) -> list[str]:
    """A tracked file must not live in a local-only folder or be the local instructions."""
    parts = Path(path).parts
    bad = ("pri" + "vate", "." + "cla" + "ude", LOCAL_INSTRUCTIONS)
    return ["local-only path"] if any(part in bad for part in parts) else []


def scan_files(files: list[Path]) -> list[str]:
    offenders = []
    for file in files:
        try:
            name = file.relative_to(config.REPO_ROOT).as_posix()
        except ValueError:
            name = file.name
        offenders.extend(f"{name}: {rule}" for rule in scan_path(name))
        text = readable_text(file)
        if text is not None:
            offenders.extend(f"{name}: {rule}" for rule in scan_text(text, name))
    return offenders


def test_tracked_files_are_clean():
    assert scan_files(tracked_files()) == []


def test_scanner_detects_each_violation():
    home = "/" + "Users" + "/" + "someone" + "/data"
    linux = "/" + "home" + "/" + "someone" + "/data"
    trailer = "Co-" + "Authored" + "-By: Someone <someone@example.org>"
    generated = "Gene" + "rated with a tool"
    cases = {
        "home path": [f"path = '{home}'", f"cd {linux}"],
        "attribution trailer": [f"fix\n\n{trailer}"],
        "generated-with line": [generated, f"> {generated}"],
        "private folder": [f"see {PRIVATE_FOLDER}notes.md"],
        "local tool folder": [f"cp {LOCAL_TOOL_FOLDER}settings.json ."],
        "local instructions file": [f"read {LOCAL_INSTRUCTIONS} first"],
    }
    for rule, samples in cases.items():
        for sample in samples:
            assert rule in scan_text(sample), (rule, sample)


def test_scanner_ignores_clean_text():
    clean = [
        "Run make serve, then open http://127.0.0.1:8000/docs.",
        "A report generated with Evidently, in the middle of a line.",
        "/private/var/folders/tmp is a macOS temporary path, not a project folder.",
        "Use the privatekey option, a private method or a private network.",
        "Co-author credits are written in the README.",
        "",
    ]
    for sample in clean:
        assert scan_text(sample) == [], sample


def test_scanner_checks_workflow_triggers_not_comments():
    risky = f"on:\n  {TRUSTED_TRIGGER_RISK}:\n    types: [opened]\njobs: {{}}\n"
    risky_list = f"on: [push, {TRUSTED_TRIGGER_RISK}]\njobs: {{}}\n"
    risky_text = f"on: {TRUSTED_TRIGGER_RISK}\njobs: {{}}\n"
    commented = (
        f"on: [push, pull_request]  # never {TRUSTED_TRIGGER_RISK}\njobs: {{}}\n"
    )
    path = ".github/workflows/example.yml"

    for text in (risky, risky_list, risky_text):
        assert "risky workflow trigger" in scan_text(text, path)
    assert scan_text(commented, path) == []
    # Outside the workflow folder the text is not parsed as a workflow.
    assert "risky workflow trigger" not in scan_text(risky, "docs/example.yml")


def test_scanner_flags_local_only_paths():
    assert scan_path("pri" + "vate/notes.md") == ["local-only path"]
    assert scan_path("." + "cla" + "ude/settings.json") == ["local-only path"]
    assert scan_path(LOCAL_INSTRUCTIONS) == ["local-only path"]
    assert scan_path("docs/06-monitoring.md") == []


def test_a_violating_file_makes_the_scan_report_it(tmp_path):
    bad = tmp_path / "notes.md"
    bad.write_text("see " + PRIVATE_FOLDER + "notes.md\n")
    good = tmp_path / "readme.md"
    good.write_text("A clean file.\n")

    assert scan_files([good]) == []
    assert scan_files([good, bad]) == ["notes.md: private folder"]
