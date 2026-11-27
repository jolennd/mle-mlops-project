# Notebook baseline (reference before refactoring)

Source: `01-train-ml-model.ipynb`, run unchanged in logic on a copy in a scratch folder outside the repository. The tracked notebook was not modified or run in place. Data: January 2024 green taxi file, see `docs/02-data-sources.md` for its SHA-256. Run date: 2026-11-27. Versions: pandas 3.0.6, scikit-learn 1.9.1, MLflow 3.17.2.

Split: random 80/20, `train_test_split(random_state=42, test_size=0.2)`. This is the leakage finding in ADR 0001. These numbers are a reference only and are not compared like for like with the later time split.

| Quantity | Value |
|---|---|
| Rows before cleaning | 56551 |
| Rows after cleaning | 52386 |
| Training rows | 41908 |
| Validation rows | 10478 |
| Linear regression RMSE (minutes) | 5.068848960741818 |
| Training-mean baseline RMSE (minutes) | 8.758593548232962 |
| Training mean duration (minutes) | 13.575373437052592 |

The training-mean baseline predicts the mean duration of the training rows for every validation row.

Pinned in `tests/golden/notebook_baseline.json`. Checked by `tests/data_gates/test_notebook_baseline.py` (marker `data`, needs the downloaded file) and `tests/unit/test_baseline_golden.py` (fast).

MLflow stayed local: tracking URI from the environment, a SQLite store in the scratch folder. `mlflow.db`, `mlruns` and `mlartifacts` are git-ignored. The server, when used, binds to 127.0.0.1 only (`.env.example`, `make/registry.mk`).
