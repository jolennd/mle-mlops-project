"""Download hardening: no redirect to another host, hash recorded only after the file
is known to be readable, an existing record is never overwritten. No network."""

import hashlib
import io
import json

import pandas as pd
import pytest

from taxi_mlops.ingest.download import (
    DownloadError,
    check_final_url,
    download_partition,
)

PARTITION = "2024-01"
URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/green_tripdata_2024-01.parquet"


def _parquet_bytes() -> bytes:
    buffer = io.BytesIO()
    pd.DataFrame({"PULocationID": [1, 2, 3]}).to_parquet(buffer)
    return buffer.getvalue()


def _fetch(content: bytes):
    def fetch(url, dest):
        dest.write_bytes(content)

    return fetch


def test_redirect_to_a_different_host_is_refused():
    with pytest.raises(DownloadError, match="(?i)host|redirect"):
        check_final_url(URL, "https://evil.example.org/green_tripdata_2024-01.parquet")


def test_redirect_to_http_is_refused():
    with pytest.raises(DownloadError, match="(?i)https"):
        check_final_url(URL, URL.replace("https://", "http://"))


def test_same_host_final_url_is_accepted():
    check_final_url(URL, URL)
    check_final_url(URL, URL + "?download=1")


def test_first_download_records_hash_after_readability_check(tmp_path):
    content = _parquet_bytes()
    hashes_path = tmp_path / "data_hashes.json"

    download_partition(
        PARTITION,
        fetch=_fetch(content),
        staging_dir=tmp_path / "raw",
        hashes_path=hashes_path,
    )

    assert json.loads(hashes_path.read_text()) == {
        PARTITION: {
            "sha256": hashlib.sha256(content).hexdigest(),
            "md5": hashlib.md5(content).hexdigest(),
            "size": len(content),
        }
    }


def test_unreadable_first_download_records_nothing(tmp_path):
    hashes_path = tmp_path / "data_hashes.json"

    with pytest.raises(DownloadError):
        download_partition(
            PARTITION,
            fetch=_fetch(b"not a parquet file"),
            staging_dir=tmp_path / "raw",
            hashes_path=hashes_path,
        )

    assert not hashes_path.exists()


def test_existing_record_is_never_overwritten(tmp_path):
    hashes_path = tmp_path / "data_hashes.json"
    record = {PARTITION: {"sha256": "0" * 64, "md5": "0" * 32, "size": 1}}
    hashes_path.write_text(json.dumps(record))

    with pytest.raises(DownloadError, match="(?i)sha-?256|hash"):
        download_partition(
            PARTITION,
            fetch=_fetch(_parquet_bytes()),
            staging_dir=tmp_path / "raw",
            hashes_path=hashes_path,
        )

    assert json.loads(hashes_path.read_text()) == record
