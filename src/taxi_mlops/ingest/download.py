"""Download one monthly file into the staging folder.

The file is written to a temporary file in the staging folder. It is renamed to its final
name only after it was read as Parquet and, when a hash is recorded, after its SHA-256
matched the recorded value. A failed step leaves no file behind. A hash is recorded only
on the first download of a partition, after the readability check passed.

Run one partition: python -m taxi_mlops.ingest.download <partition> [--force]
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit

import pyarrow.parquet as pq

from taxi_mlops import config

TIMEOUT_SECONDS = 60
CHUNK_BYTES = 1024 * 1024


class DownloadError(RuntimeError):
    """A download step failed. No file is left under the final name."""


def build_url(partition: str, base_url: str | None = None) -> str:
    """Build the file link from the base URL and the file name pattern in config."""
    base = config.validate_https_url(base_url or config.DOWNLOAD_BASE_URL)
    return f"{base}/{config.DOWNLOAD_FILE_PATTERN.format(partition=partition)}"


def check_final_url(requested: str, final: str) -> None:
    """Refuse a final URL that is not https or is on another host than the request."""
    final_parts = urlsplit(final)
    if final_parts.scheme != "https":
        raise DownloadError(
            f"redirect target is not https: {final_parts.scheme or 'none'}"
        )
    if (final_parts.hostname or "").lower() != (
        urlsplit(requested).hostname or ""
    ).lower():
        raise DownloadError(
            f"redirect to a different host refused: {final_parts.hostname} "
            f"instead of {urlsplit(requested).hostname}"
        )


class _SameHostRedirects(urllib.request.HTTPRedirectHandler):
    def __init__(self, requested: str):
        self.requested = requested

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_final_url(self.requested, newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch_https(url: str, dest: Path) -> None:
    """Fetch the URL into dest. Redirects are followed only within the same host."""
    config.validate_https_url(url)
    opener = urllib.request.build_opener(_SameHostRedirects(url))
    with opener.open(url, timeout=TIMEOUT_SECONDS) as response:
        check_final_url(url, response.geturl())
        if response.status != 200:
            raise DownloadError(f"unexpected HTTP status {response.status}")
        with dest.open("wb") as out:
            shutil.copyfileobj(response, out, CHUNK_BYTES)


def file_digests(path: Path) -> dict:
    """SHA-256, MD5 (what DVC records) and size of a file."""
    sha256 = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            sha256.update(chunk)
            md5.update(chunk)
            size += len(chunk)
    return {"sha256": sha256.hexdigest(), "md5": md5.hexdigest(), "size": size}


def _recorded_sha256(partition: str, hashes: dict | None, hashes_path: Path | None):
    entry = (hashes or {}).get(partition)
    if entry is None and hashes_path is not None and hashes_path.is_file():
        entry = json.loads(hashes_path.read_text()).get(partition)
    return entry["sha256"] if isinstance(entry, dict) else entry


def _record(partition: str, digests: dict, hashes_path: Path) -> None:
    current = json.loads(hashes_path.read_text()) if hashes_path.is_file() else {}
    current[partition] = digests
    hashes_path.parent.mkdir(parents=True, exist_ok=True)
    hashes_path.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")


def _verify(path: Path, partition: str, recorded: str | None) -> dict:
    try:
        pq.read_metadata(path)
    except Exception as exc:  # any parse failure means the file is not usable
        raise DownloadError(
            f"{partition}: not a readable Parquet file ({exc})"
        ) from exc
    digests = file_digests(path)
    if recorded is not None and digests["sha256"] != recorded:
        raise DownloadError(
            f"{partition}: SHA-256 mismatch, expected {recorded}, got {digests['sha256']}"
        )
    return digests


def download_partition(
    partition: str,
    *,
    fetch: Callable[[str, Path], None] = fetch_https,
    staging_dir: Path | None = None,
    hashes: dict | None = None,
    hashes_path: Path | None = None,
    force: bool = False,
) -> Path:
    """Download one partition into the staging folder and return the final path."""
    if partition not in config.PARTITIONS:
        raise DownloadError(
            f"partition {partition!r} is not in {list(config.PARTITIONS)}"
        )
    staging = Path(staging_dir) if staging_dir is not None else config.STAGING_DIR
    final = staging / config.DOWNLOAD_FILE_PATTERN.format(partition=partition)
    recorded = _recorded_sha256(partition, hashes, hashes_path)

    if final.exists() and not force:
        if recorded is not None and file_digests(final)["sha256"] != recorded:
            raise DownloadError(
                f"{partition}: existing file does not match the recorded SHA-256"
            )
        return final

    staging.mkdir(parents=True, exist_ok=True)
    temporary = staging / f".{final.name}.part"
    try:
        try:
            fetch(build_url(partition), temporary)
        except DownloadError:
            raise
        except Exception as exc:
            raise DownloadError(f"{partition}: download failed ({exc})") from exc
        digests = _verify(temporary, partition, recorded)
        os.replace(temporary, final)
    finally:
        temporary.unlink(missing_ok=True)

    if recorded is None and hashes_path is not None:
        _record(partition, digests, hashes_path)
    return final


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download one monthly file.")
    parser.add_argument("partition", help="for example 2024-01")
    parser.add_argument("--force", action="store_true", help="download again")
    args = parser.parse_args(argv)
    try:
        path = download_partition(
            args.partition, hashes_path=config.DATA_HASHES_PATH, force=args.force
        )
    except DownloadError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"ok: {path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
