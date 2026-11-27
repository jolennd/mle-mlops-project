# ADR 1: Random split in the notebook is a leakage finding
Status: accepted
Context: The supplied notebook splits January 2024 with `train_test_split(random_state=42, test_size=0.2)`. Trips close in time share conditions (weather, events, traffic) and can land on both sides, so the test RMSE is optimistic. The label horizon is 60 minutes.
Decision: Reproduce the random split once, only to verify the notebook's baseline (RMSE and row counts) before refactoring. When training is rebuilt, split by pickup date with an embargo of at least 60 minutes. The test set is read once, after a baseline lock.
Consequences: Numbers from the random split are a reference only and are not compared with the time split result as like for like. The cutoff date is recorded in `config.py` when training is rebuilt.
