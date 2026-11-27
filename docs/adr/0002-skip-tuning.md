# ADR 2: Skip the tuning and evaluation phase
Status: accepted
Context: The brief asks for a small model and a reproducible workflow, not a better model. The model is a linear regression with no hyperparameters worth tuning.
Decision: No tuning phase. Training reports one test-set evaluation against the locked training-mean baseline.
Consequences: No tuning plan or trial records. Add a new ADR before tuning is introduced.
