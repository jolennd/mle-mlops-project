"""R24: no secrets in committed files.

Every search pattern is built from pieces, so this file does not match itself.
"""

import re
import subprocess
from pathlib import Path

from test_notebook_thin import find_home_paths

from taxi_mlops import config

MAX_BYTES = 2_000_000
SKIP_NAMES = {"uv.lock"}
SKIP_SUFFIXES = {".parquet", ".dvc", ".png", ".jpg", ".ico", ".skops", ".pkl"}
SECRET_FILE_SUFFIXES = (".pem", ".key", ".p12", ".pfx")

_NAMES = "|".join(("pass" + "word", "pass" + "wd", "sec" + "ret", "to" + "ken"))
_NAMES += "|" + "|".join(("api" + "_key", "api" + "key", "private" + "_key"))

# (rule name, compiled pattern). The first group of the assignment rule is the key.
RULES = {
    "private key block": re.compile(
        "-----BEGIN " + r"(?:[A-Z]+ )?PRIVATE" + " KEY-----"
    ),
    "cloud access key": re.compile(r"\bAK" + r"IA[0-9A-Z]{16}\b"),
    "git host token": re.compile(
        r"\bgh" + r"[pousr]_[A-Za-z0-9]{36,}|github" + r"_pat_[A-Za-z0-9_]{20,}"
    ),
    "chat token": re.compile(r"\bxox" + r"[baprs]-[A-Za-z0-9-]{10,}"),
    "credentials in url": re.compile(r"://[^/\s:@$]+:[^/\s:@$]+@"),
    "literal assignment": re.compile(
        r"(?i)\b[A-Za-z0-9_]*(?:" + _NAMES + r")\s*[:=]\s*[\"']?"
        r"(?![$<{\"'\s#])[^\s\"'#]{8,}"
    ),
}


def scan_text(text: str) -> list[str]:
    """Names of the rules that match the text."""
    return [name for name, pattern in RULES.items() if pattern.search(text)]


def tracked_files() -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=config.REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [config.REPO_ROOT / name for name in out.split("\0") if name]


def readable_text(path: Path) -> str | None:
    if path.name in SKIP_NAMES or path.suffix in SKIP_SUFFIXES:
        return None
    if not path.is_file() or path.stat().st_size > MAX_BYTES:
        return None
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None


def test_no_secrets_in_tracked_files():
    offenders = []
    for path in tracked_files():
        relative = path.relative_to(config.REPO_ROOT)
        if path.name.startswith(".env") and path.name != ".env.example":
            offenders.append(f"{relative}: environment file is tracked")
        if path.suffix in SECRET_FILE_SUFFIXES:
            offenders.append(f"{relative}: key file is tracked")
        text = readable_text(path)
        if text is not None:
            offenders.extend(f"{relative}: {rule}" for rule in scan_text(text))

    assert offenders == []


def test_monitoring_files_contain_no_home_paths():
    monitoring = [
        p
        for p in tracked_files()
        if p.relative_to(config.REPO_ROOT).parts[0] == "monitoring"
    ]
    assert monitoring, "no tracked files under monitoring/"
    extra = [config.REPO_ROOT / ".env.example"]
    adr = config.REPO_ROOT / "docs" / "adr" / "0012-monitoring-services.md"
    assert adr.is_file(), "missing docs/adr/0012-monitoring-services.md"

    for path in [*monitoring, *extra, adr]:
        text = readable_text(path)
        assert text is not None, path
        assert find_home_paths(text) == [], str(path.relative_to(config.REPO_ROOT))


def test_guards_detect_planted_secrets():
    planted = {
        "private key block": "-----BEGIN " + "RSA PRIVATE" + " KEY-----\nabc",
        "cloud access key": "AK" + "IA" + "A1B2C3D4E5F6G7H8",
        "git host token": "gh" + "p_" + "a" * 36,
        "chat token": "xox" + "b-" + "1234567890-abcdef",
        "credentials in url": "https://user:" + "hunter22" + "@example.org/x",
        "literal assignment": "GF_SECURITY_ADMIN_" + "PASS" + "WORD: " + "abcdefgh1234",
    }
    for rule, sample in planted.items():
        assert rule in scan_text(sample), rule

    clean = [
        "GF_SECURITY_ADMIN_"
        + "PASS"
        + "WORD: ${GRAFANA_ADMIN_"
        + "PASS"
        + "WORD:?set it}",
        "GRAFANA_ADMIN_" + "PASS" + "WORD=",
        "sqlite+pysqlite:///:memory:",
        "to" + "ken = None",
    ]
    for sample in clean:
        assert scan_text(sample) == [], sample
