| Source | Location | Refresh | Owner | Notes |
|---|---|---|---|---|
| TLC green taxi trips, January 2024 (training) | https://d37ci6vzurychx.cloudfront.net/trip-data/green_tripdata_2024-01.parquet | TLC publishes monthly; this file is fixed for the project | NYC Taxi and Limousine Commission | Hash recorded at download. Tracked with DVC. Zone IDs and timestamps only, no personal data. |
| TLC green taxi trips, January 2024: recorded download | Saved as `data/raw/green_tripdata_2024-01.parquet` (git-ignored, never committed). DVC pointer: `data/raw/green_tripdata_2024-01.parquet.dvc` | Downloaded 2026-11-27 | Project | SHA-256 `1512a953bed564ac68dcb622827424dfb4f68ad93c2a4572e50ef6ab0b09c1ad`, MD5 `33f3af0093a4bea95512fbd0df7f1b84` (the hash DVC records), size 1362284 bytes. 56551 rows, 20 columns. A second download through the download step gave the same SHA-256. |
| TLC green taxi trips, February 2024 (current data for drift monitoring) | https://d37ci6vzurychx.cloudfront.net/trip-data/green_tripdata_2024-02.parquet | Fixed for the project | NYC Taxi and Limousine Commission | Never used for training, model choice or the cutoff. |
| TLC green taxi trips, February 2024: recorded download | Saved as `data/raw/green_tripdata_2024-02.parquet` (git-ignored, never committed). DVC pointer: `data/raw/green_tripdata_2024-02.parquet.dvc` | Downloaded 2026-11-27 | Project | SHA-256 `cb7eb405ee7e795c9fd6b8ad1b291f46f4e0a1cd60a57067b0aaca2420e8bc5d`, MD5 `8d7c4dbf6c7d21d51eb8c5a519043a74`, size 1283805 bytes. This hash was recorded on first download from the official host over https, after the file passed the readability check. There was no earlier value to compare with. |

## Recorded values

`data_hashes.json` at the repository root holds the SHA-256, MD5 and size of each file. The download step reads it and refuses a file that does not match, before the file is renamed into place. The DVC pointer files carry the MD5 and size, and `tests/integration/test_dvc_metadata.py` checks them against `data_hashes.json`. A changed hash means a new version of the data and needs an ADR.

Link check (read-only HEAD request, 2026-11-27): both file URLs answered HTTP 200 with the sizes above.

Downloads accept https only, from the one official host, and refuse a redirect to another host (ADR 0007). DVC has no remote (ADR 0008).

## Exploration findings

The findings are computed on the training rows only and are in `docs/05-exploration-findings.md` (`make eda`). What they mean for the project:

- After the 60 minute embargo, 43319 January rows are on the training side. Cleaning to the brief's bounds keeps 40165, the same count as the time split in `docs/04-baseline.md`.
- The file has trips with a pickup in December 2023, before the partition month. The brief does not exclude them and the training bounds do not depend on them, so they stay in and are reported here.
- `trip_distance` and duration have extreme values (a maximum distance of 201421.68 miles and a duration of almost 24 hours). The brief's bounds (1 to 60 minutes, 0.1 to 100 miles) remove them, as in the notebook.
- `ehail_fee` is always missing. Six other columns (`store_and_fwd_flag`, `RatecodeID`, `passenger_count`, `payment_type`, `trip_type`, plus `congestion_surcharge`) are missing in about 6 percent of rows. None of them is a feature.
- The three feature columns have no missing values.
