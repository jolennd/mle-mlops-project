# ADR 6: Leakage scan of the refactored code
Status: accepted
Context: The refactor moves the notebook logic into the `taxi_mlops` package. A scan after the move checks for fit before split, global scaling, and the target in the features. ADR 0001 already records the random split. The scan covers the current code in `src/taxi_mlops/`.
Decision: Scanned and found as follows.
- Features: `PULocationID`, `DOLocationID` and `trip_distance` only. The target `duration` and the pickup and dropoff times are not features. `trip_distance` is the taximeter distance of a completed trip, so the model is a historical replay model, as stated in the brief.
- Label: duration in minutes from the pickup and dropoff times, kept between 1 and 60 minutes. The horizon is 60 minutes (`LABEL_HORIZON_MINUTES`).
- Split: the notebook's random 80/20 split is kept only as an explicit option (ADR 0001). The default is the time split by pickup time, with the cutoff and embargo from `config.py`. `split_time` refuses an embargo below the label horizon.
- Fitted steps: the only fitted steps are the `DictVectorizer` and the linear regression. Both are fitted on training rows after the split. There is no scaling, imputing or target encoding. `test_transforms_fit_on_training_rows_only` covers this.
- Cleaning: the duration and distance filters only reshape rows and learn nothing from data, so they run before the split.
Consequences: No leakage beyond ADR 0001 was found, and no extra fix is needed. Results from the random split are a reference only. The cutoff of 2024-01-25 was chosen by the human and not tuned on the validation rows. Scaling or other fitted steps added later must go inside the training fold and need a new check.
