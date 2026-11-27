# ADR 5: The data phase runs on the files-only path, with no database
Status: accepted
Context: The source is two fixed Parquet files and the model reads rows from the training file. There is no warehouse, no shared table and no application that queries the data. The database and transform axes are set to later.
Decision: The data phase downloads the January and February 2024 files with a recorded hash, versions the January file with DVC, and writes exploration findings from training rows only. No database, no transform tool and no database connection setting.
Consequences: Data checks run against files. Add a new ADR before a database or transform tool is introduced.
