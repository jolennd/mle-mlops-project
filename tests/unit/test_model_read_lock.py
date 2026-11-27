"""read_lock: read the pinned model record without loading any model."""

import json

import pytest


def test_read_lock_ok_missing_and_invalid(tmp_path, monkeypatch):
    from taxi_mlops import config, model

    lock_path = tmp_path / "nested" / "model_lock.json"
    monkeypatch.setattr(config, "MODEL_LOCK_PATH", lock_path)

    with pytest.raises(FileNotFoundError) as missing:
        model.read_lock()
    assert "model_lock.json" in str(missing.value)
    assert str(tmp_path) not in str(missing.value)

    lock_path.parent.mkdir(parents=True)
    lock_path.write_text("{not json")
    with pytest.raises(ValueError, match="lock file is not valid JSON"):
        model.read_lock()

    record = {
        "model_name": "m",
        "alias": "production",
        "version": "3",
        "sha256": "a" * 64,
    }
    lock_path.write_text(json.dumps(record))
    assert model.read_lock() == record
