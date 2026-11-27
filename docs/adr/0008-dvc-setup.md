# ADR 8: DVC setup for the training and monitoring files
Status: accepted
Context: The January and February files must be versioned without committing data, and the repository becomes public.
Decision: DVC is used only through `dvc add` for the two Parquet files, with no pipeline stages. The `.dvc` pointer files are tracked by git and the data files stay ignored (`data/raw/*` with `!data/raw/*.dvc`). DVC anonymous analytics are off (`core.analytics false` in `.dvc/config`). No DVC remote is configured, so no credentials exist. The pointer files carry the MD5 and size, which a test compares with `data_hashes.json`. Only core DVC is installed, with no cloud extras.
Consequences: Anyone who clones the repository downloads the public files with the download step and checks them against `data_hashes.json`, then `dvc status` shows them as unchanged. Adding a remote or pipeline stages needs a new ADR.
