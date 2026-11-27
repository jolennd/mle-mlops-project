"""docs/02-data-sources.md repeats the values in data_hashes.json, and only those."""

import json
import re

from taxi_mlops import config

DOCS = config.REPO_ROOT / "docs" / "02-data-sources.md"


def _recorded():
    return json.loads(config.DATA_HASHES_PATH.read_text())


def test_docs_values_equal_data_hashes_json():
    text = DOCS.read_text()
    recorded = _recorded()
    assert set(recorded) == set(config.PARTITIONS)
    for partition, values in recorded.items():
        assert values["sha256"] in text, f"{partition}: SHA-256 missing in docs"
        assert values["md5"] in text, f"{partition}: MD5 missing in docs"
        assert str(values["size"]) in text, f"{partition}: size missing in docs"
    docs_sha256 = set(re.findall(r"\b[0-9a-f]{64}\b", text))
    assert docs_sha256 == {v["sha256"] for v in recorded.values()}


def test_docs_say_february_hash_was_recorded_on_first_download():
    text = DOCS.read_text().lower()
    assert "first download" in text
    assert "official host" in text
    assert "https" in text
