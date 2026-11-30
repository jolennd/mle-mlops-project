"""R10 and R11: the leakage finding and the held-out slice decision are recorded."""

from pathlib import Path

ADR_DIR = Path(__file__).resolve().parents[2] / "docs" / "adr"


def _text(name: str) -> str:
    return (ADR_DIR / name).read_text()


def test_leakage_adr_exists():
    text = _text("0001-random-split-leakage.md")
    assert text.startswith("# ADR 1")
    assert "Status: accepted" in text
    assert "random" in text.lower()
    assert "leakage" in text.lower()
    assert "embargo" in text.lower()


def test_heldout_slice_adr_retires_r11_and_keeps_r12():
    text = _text("0009-single-heldout-slice.md")
    assert "Status: accepted" in text
    assert "R11" in text
    assert "R12" in text
    assert "ADR 0002" in text
    for skipped in ("Cross-validation folds", "Per-fold scores", "naive reference"):
        assert skipped in text
    assert "Behavioral tests" in text


def test_monitoring_adr_exists():
    text = _text("0012-monitoring-services.md")
    assert text.startswith("# ADR 12")
    assert "Status: accepted" in text
    for word in ("ADR 0004", "Prometheus", "Grafana", "127.0.0.1", "digest"):
        assert word in text, word
    assert "host.docker.internal" in text
    assert "MLflow" in text
