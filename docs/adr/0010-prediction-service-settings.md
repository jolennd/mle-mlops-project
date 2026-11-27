# ADR 10: Prediction service host, port and input bounds
Status: accepted
Context: The project adds one local prediction service. The brief requires every port on 127.0.0.1 and configuration only from the environment. The brief gives the trip distance range used for cleaning (0.1 to 100 miles) but no zone range.
Decision:
- Host and port come from `API_HOST` and `API_PORT`, defaults 127.0.0.1 and 8000. The settings accept only the literal `127.0.0.1` and `::1` as host and refuse anything else, including `localhost`, `0.0.0.0` and an empty value, when the settings load.
- Zone IDs (`PULocationID`, `DOLocationID`) must be integers from 1 to 265, inclusive, the TLC taxi zone ID range. Anything else returns 422.
- `trip_distance` must be from 0.1 to 100 miles, inclusive, the same range the training rows were cleaned to. Anything else returns 422.
- A request holds 1 to 1000 trips.
- A zone that is valid but never appeared in the training rows is ignored by the vectorizer (it has no column for it), so the prediction for that trip then rests on distance alone. The service does not flag this.
Consequences: The service cannot be bound beyond this laptop without a new ADR. Predictions for rare zones are less specific than for common ones. The bounds are checked by `tests/integration/test_contract_api.py` and the settings by the loopback test.
