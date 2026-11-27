# ADR 9: One held-out time slice, no separate test slice
Status: accepted
Context: The model is a linear regression with no hyperparameters worth tuning, and no candidate models are compared (ADR 0002). A separate test slice exists to protect a final number from tuning and model selection. Neither happens here. The brief asks for a time split with a 60 minute embargo (ADR 0001).
Decision: Use one held-out time slice, the days from the cutoff on, and no separate test slice. Requirement R11 (test rows unreadable before the baseline lock) is retired. Requirement R12 stays: the training-mean baseline RMSE is committed in `reports/results/baseline_lock.json`, and the model RMSE is compared with it. This supersedes the wording "test-set evaluation" in ADR 0002 and "the test set is read once" in ADR 0001: the held-out slice is the only evaluation.
Skipped, with the reason (no tuning per ADR 0002, a single time split, the training mean already serves as the naive reference, and the project does not require them):
- Cross-validation folds and `cv_folds.json`.
- Per-fold scores.
- A separate naive reference model.
- Behavioral tests (MFT, INV, DIR cases).
Consequences: The reported RMSE comes from the same slice that was used to check the model, so it is not protected from selection. This is acceptable because nothing is selected. Add a new ADR before any tuning or model comparison, and restore a separate test slice at that point.
