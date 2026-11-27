| Source | Location | Refresh | Owner | Notes |
|---|---|---|---|---|
| TLC green taxi trips, January 2024 (training) | https://d37ci6vzurychx.cloudfront.net/trip-data/green_tripdata_2024-01.parquet | TLC publishes monthly; this file is fixed for the project | NYC Taxi and Limousine Commission | Hash recorded at download. Tracked with DVC. Zone IDs and timestamps only, no personal data. |
| TLC green taxi trips, January 2024: recorded download | Saved as `data/raw/green_tripdata_2024-01.parquet` (git-ignored, never committed) | Downloaded 2026-11-27 | Project | SHA-256 `1512a953bed564ac68dcb622827424dfb4f68ad93c2a4572e50ef6ab0b09c1ad`. 56551 rows, 20 columns. |
| TLC green taxi trips, February 2024 (current data for drift monitoring) | https://d37ci6vzurychx.cloudfront.net/trip-data/green_tripdata_2024-02.parquet | Fixed for the project | NYC Taxi and Limousine Commission | Never used for training or model choice. Hash recorded at download. |
