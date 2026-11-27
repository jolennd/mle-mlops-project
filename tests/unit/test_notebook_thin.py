"""The tracked notebook must be a clean, thin caller of the package."""

import json
import re
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parents[2] / "01-train-ml-model.ipynb"

# Home-folder prefixes are built from pieces so this file never holds them as text.
_UNIX_A = "/" + "Users" + "/"
_UNIX_B = "/" + "home" + "/"
_WIN = "C:" + "\\" + "Users"
HOME_PATH_PATTERN = (
    re.escape(_UNIX_A)
    + r"[^/\s\"]+|"
    + re.escape(_UNIX_B)
    + r"[^/\s\"]+|"
    + re.escape("C:")
    + r"\\{1,2}"
    + "Users"
)


def find_home_paths(text: str) -> list[str]:
    """Return every home-folder path found in the text."""
    return re.findall(HOME_PATH_PATTERN, text)


def notebook_has_outputs(nb: dict) -> bool:
    """True if any code cell has outputs or an execution count."""
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        if cell.get("outputs") != [] or cell.get("execution_count") is not None:
            return True
    return False


def _load() -> dict:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def _code_sources() -> list[str]:
    return [
        "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        for c in _load()["cells"]
        if c["cell_type"] == "code"
    ]


def test_notebook_has_no_outputs():
    assert not notebook_has_outputs(_load())


def test_notebook_has_no_absolute_paths():
    text = NOTEBOOK.read_text(encoding="utf-8")
    assert find_home_paths(text) == []


def test_notebook_is_thin_caller():
    sources = _code_sources()
    assert any(
        re.search(r"^\s*(from|import)\s+taxi_mlops", s, re.MULTILINE) for s in sources
    ), "no code cell imports taxi_mlops"
    for s in sources:
        assert not re.search(r"^def ", s, re.MULTILINE), (
            "a code cell defines a function"
        )
        for name in ("train_test_split", "DictVectorizer", "LinearRegression"):
            assert name not in s, f"a code cell uses {name} directly"


def test_guards_fail_on_a_bad_notebook():
    bad = {
        "cells": [
            {
                "cell_type": "code",
                "source": f"path = '{_UNIX_A}someone/data.parquet'",
                "outputs": [{"output_type": "stream", "text": "x"}],
                "execution_count": 1,
            }
        ]
    }
    clean = {
        "cells": [
            {
                "cell_type": "code",
                "source": "from taxi_mlops import cli",
                "outputs": [],
                "execution_count": None,
            }
        ]
    }
    assert notebook_has_outputs(bad)
    assert find_home_paths(json.dumps(bad))
    assert find_home_paths(_UNIX_B + "someone/x")
    assert find_home_paths(json.dumps(_WIN + "\\me"))
    assert not notebook_has_outputs(clean)
    assert find_home_paths(json.dumps(clean)) == []
