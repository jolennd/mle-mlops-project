"""DVC metadata (R6): the .dvc pointer files match data_hashes.json, are tracked by git,
the data files stay ignored, analytics are off and no remote is configured."""

import configparser
import json
import subprocess

import pytest
import yaml

from taxi_mlops import config

pytestmark = pytest.mark.integration

PARTITIONS = ("2024-01", "2024-02")


def _data_name(partition: str) -> str:
    return config.DOWNLOAD_FILE_PATTERN.format(partition=partition)


def _is_ignored(relative_path: str) -> bool:
    result = subprocess.run(
        ["git", "check-ignore", "-q", "--no-index", relative_path],
        cwd=config.REPO_ROOT,
        check=False,
    )
    assert result.returncode in (0, 1), "git check-ignore failed"
    return result.returncode == 0


def test_dvc_file_matches_recorded_hash():
    recorded = json.loads(config.DATA_HASHES_PATH.read_text())
    for partition in PARTITIONS:
        pointer = config.STAGING_DIR / f"{_data_name(partition)}.dvc"
        assert pointer.is_file(), f"missing DVC pointer file for {partition}"
        out = yaml.safe_load(pointer.read_text())["outs"][0]
        assert out["path"] == _data_name(partition)
        assert out["md5"] == recorded[partition]["md5"]
        assert out["size"] == recorded[partition]["size"]
        assert len(recorded[partition]["sha256"]) == 64


def test_dvc_files_are_not_ignored_and_data_files_are():
    for partition in PARTITIONS:
        data_file = f"data/raw/{_data_name(partition)}"
        assert _is_ignored(data_file), f"{data_file} must stay out of git"
        assert not _is_ignored(f"{data_file}.dvc"), f"{data_file}.dvc must be tracked"


def test_dvc_analytics_off_and_no_remote():
    parser = configparser.ConfigParser()
    parser.read(config.REPO_ROOT / ".dvc" / "config")
    assert parser.get("core", "analytics") == "false"
    assert not [s for s in parser.sections() if "remote" in s], (
        "no DVC remote is configured"
    )
    for section in parser.sections():
        for key in parser[section]:
            assert not any(
                w in key
                for w in ("password", "secret", "token", "access_key", "keyfile")
            )
