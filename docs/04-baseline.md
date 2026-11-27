# Baseline (reference before and after the time split)

Source: `01-train-ml-model.ipynb`, run unchanged in logic on a copy in a scratch folder outside the repository. The tracked notebook was not modified or run in place. Data: January 2024 green taxi file, see `docs/02-data-sources.md` for its SHA-256. Run date: 2026-11-27. Versions: pandas 3.0.6, scikit-learn 1.9.1, MLflow 3.17.2.

Two splits of the same cleaned rows are recorded:

- Random split: `train_test_split(random_state=42, test_size=0.2)`, the notebook's own split. This is the leakage finding in ADR 0001 and is kept only as an explicit option and as the reference.
- Time split: train on trips with pickup before 2024-01-25 00:00 minus the 60 minute embargo, validate on trips with pickup from 2024-01-25 00:00 on. Command: `train --split time` with the defaults in `config.py`.

| Quantity | Random split | Time split |
|---|---|---|
| Rows before cleaning | 56551 | 56551 |
| Rows after cleaning | 52386 | 52386 |
| Training rows | 41908 | 40165 |
| Validation rows | 10478 | 12196 |
| Linear regression RMSE (minutes) | 5.068848960741818 | 5.128575739480297 |
| Training-mean baseline RMSE (minutes) | 8.758593548232962 | 9.021924878867152 |
| Training mean duration (minutes) | 13.575373437052592 | not recorded |

The two columns do not use the same validation rows, so they are not a like for like comparison. The random split mixes trips from the whole month on both sides, so neighbouring trips share conditions and the model looks slightly better; the time split validates on the last days only and is likely the more honest number, but the difference is small (about 0.06 minutes of RMSE) and the validation rows differ. In the time split 25 cleaned rows fall inside the 60 minute embargo before the cutoff and are in neither side (52386 minus 40165 minus 12196).

The training-mean baseline predicts the mean duration of the training rows for every validation row.

The random-split column is pinned in `tests/golden/notebook_baseline.json`. It is checked by `tests/data_gates/test_notebook_baseline.py` (marker `data`, needs the downloaded file) and `tests/unit/test_baseline_golden.py` (fast). The time-split column comes from one training run on 2026-11-27 and is not pinned by a test yet.

MLflow stayed local: tracking URI from the environment, a SQLite store. `mlflow.db`, `mlruns` and `mlartifacts` are git-ignored. The server, when used, binds to 127.0.0.1 only (`.env.example`, `make/registry.mk`).
