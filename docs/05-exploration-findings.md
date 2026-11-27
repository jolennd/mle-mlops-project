# Exploration findings

Computed on the training rows only: trips with pickup before 2024-01-24 23:00:00 (the cutoff 2024-01-25 00:00:00 minus an embargo of 60 minutes). Later rows are not used in any number.

## Counts
- Training rows before cleaning: 43319
- Training rows after cleaning (duration 1 to 60 minutes, distance 0.1 to 100 miles): 40165

## Ranges (training rows before cleaning)
- lpep_pickup_datetime: 2023-12-31 14:38:47 to 2024-01-24 22:57:59
- trip_distance: 0.0 to 201421.68
- PULocationID: 1.0 to 265.0
- DOLocationID: 1.0 to 265.0
- duration_minutes: 0.0 to 1438.98

## Missing rates (share of training rows)
- VendorID: 0.0000
- lpep_pickup_datetime: 0.0000
- lpep_dropoff_datetime: 0.0000
- store_and_fwd_flag: 0.0599
- RatecodeID: 0.0599
- PULocationID: 0.0000
- DOLocationID: 0.0000
- passenger_count: 0.0599
- trip_distance: 0.0000
- fare_amount: 0.0000
- extra: 0.0000
- mta_tax: 0.0000
- tip_amount: 0.0000
- tolls_amount: 0.0000
- ehail_fee: 1.0000
- improvement_surcharge: 0.0000
- total_amount: 0.0000
- payment_type: 0.0599
- trip_type: 0.0599
- congestion_surcharge: 0.0599
