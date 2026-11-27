"""Unit tests for the download step (R5). No network: every test uses a fake fetch.

The fake fetch has the same shape as the real one: fetch(url, dest) writes the file at
dest. The download writes to a temporary file in the staging folder, checks that the file
is readable and that its SHA-256 matches the recorded value (when one exists), and only
then renames it to the final name.
"""

import hashlib
import io

import pandas as pd
import pytest

from taxi_mlops.ingest.download import DownloadError, download_partition

PARTITION = "2024-01"
FINAL_NAME = "green_tripdata_2024-01.parquet"


def _parquet_bytes(rows: int = 3) -> bytes:
    frame = pd.DataFrame(
        {"PULocationID": list(range(rows)), "trip_distance": [1.5] * rows}
    )
    buffer = io.BytesIO()
    frame.to_parquet(buffer)
    return buffer.getvalue()


def _fetch_returning(content: bytes, calls: list | None = None):
    def fetch(url, dest):
        if calls is not None:
            calls.append(url)
        dest.write_bytes(content)

    return fetch


def _files(folder):
    return sorted(p.name for p in folder.iterdir()) if folder.exists() else []


def test_download_writes_staged_files(tmp_path):
    staging = tmp_path / "raw"
    calls: list[str] = []

    path = download_partition(
        PARTITION, fetch=_fetch_returning(_parquet_bytes(), calls), staging_dir=staging
    )

    assert path == staging / FINAL_NAME
    assert _files(staging) == [FINAL_NAME]
    assert len(calls) == 1
    assert calls[0].startswith("https://")
    assert calls[0].endswith(FINAL_NAME)


def test_download_failure_is_loud(tmp_path):
    staging = tmp_path / "raw"

    def failing_fetch(url, dest):
        dest.write_bytes(b"partial")
        raise OSError("connection reset")

    with pytest.raises(DownloadError):
        download_partition(PARTITION, fetch=failing_fetch, staging_dir=staging)

    assert _files(staging) == []


def test_download_hash_matches_recorded(tmp_path):
    content = _parquet_bytes()
    recorded = hashlib.sha256(content).hexdigest()
    staging = tmp_path / "raw"

    path = download_partition(
        PARTITION,
        fetch=_fetch_returning(content),
        staging_dir=staging,
        hashes={PARTITION: recorded},
    )

    assert hashlib.sha256(path.read_bytes()).hexdigest() == recorded

    other = tmp_path / "other"
    with pytest.raises(DownloadError, match="(?i)sha-?256|hash"):
        download_partition(
            PARTITION,
            fetch=_fetch_returning(content),
            staging_dir=other,
            hashes={PARTITION: "0" * 64},
        )
    # The mismatch is found before the rename: no final file and no temporary file remain.
    assert _files(other) == []


def test_download_skips_existing_unless_forced(tmp_path):
    staging = tmp_path / "raw"
    staging.mkdir()
    existing = staging / FINAL_NAME
    existing.write_bytes(b"existing content")
    calls: list[str] = []
    new_content = _parquet_bytes(rows=5)

    path = download_partition(
        PARTITION, fetch=_fetch_returning(new_content, calls), staging_dir=staging
    )

    assert path == existing
    assert calls == []
    assert existing.read_bytes() == b"existing content"

    forced = download_partition(
        PARTITION,
        fetch=_fetch_returning(new_content, calls),
        staging_dir=staging,
        force=True,
    )

    assert len(calls) == 1
    assert forced.read_bytes() == new_content
    assert _files(staging) == [FINAL_NAME]


def test_download_unreadable_file_is_loud(tmp_path):
    staging = tmp_path / "raw"

    with pytest.raises(DownloadError, match="(?i)readable|parquet"):
        download_partition(
            PARTITION,
            fetch=_fetch_returning(b"this is not a parquet file"),
            staging_dir=staging,
        )

    assert _files(staging) == []
