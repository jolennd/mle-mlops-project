| Req | Requirement | Stage | Test name | Status |
|---|---|---|---|---|
| R1 | Notebook run unchanged; RMSE and row counts recorded as the reference | 1 | tests/data_gates/test_notebook_baseline.py::test_reference_rmse_and_row_counts_recorded; tests/unit/test_baseline_golden.py::test_golden_row_counts_consistent | done |
| R2 | Training code outside the notebook; preprocessing output equals the notebook's on a fixed sample | 1 | tests/unit/test_pipeline_matches_notebook.py::test_pipeline_matches_golden; tests/unit/test_data.py::test_clean_bounds_inclusive_and_columns | done |
| R3 | Repeatable training command | 1 | tests/integration/test_cli.py::test_train_command_writes_model | done |
| R4 | Trained model saved at a predictable path, with feature schema, version and locked metrics | 4 | tests/integration/test_contract_artifact.py::test_artifact_round_trips | done |
| R5 | January 2024 data downloaded with a recorded hash | 2 | tests/unit/test_data_download.py::test_download_hash_matches_recorded; tests/unit/test_download_hardening.py::test_first_download_records_hash_after_readability_check; tests/unit/test_data_docs_hashes.py::test_docs_values_equal_data_hashes_json | done |
| R6 | Training data versioned with DVC; metadata committed | 2 | tests/integration/test_dvc_metadata.py::test_dvc_file_matches_recorded_hash; tests/integration/test_dvc_metadata.py::test_dvc_files_are_not_ignored_and_data_files_are | done |
| R7 | Exploration uses training rows only and writes findings | 2 | tests/unit/test_eda_findings.py::test_findings_use_training_rows_only; tests/unit/test_eda_findings.py::test_committed_findings_are_clean_and_no_images_in_docs | done |
| R8 | Label is duration in minutes with a 60 minute horizon | 4 | tests/unit/test_labels.py::test_duration_minutes_and_horizon | done |
| R9 | Time split by pickup date with an embargo of at least 60 minutes | 4 | tests/unit/test_split_time.py::test_embargo_covers_label_horizon; tests/unit/test_split_time.py::test_split_time_rejects_embargo_below_label_horizon | done (split code and tests exist; locked training run is stage 4) |
| R10 | Random split recorded as a leakage finding and replaced by the time split | 0, 4 | tests/unit/test_split_time.py::test_split_is_temporal; ADR 0001 exists (tests/unit/test_docs.py::test_leakage_adr_exists) | done |
| R11 | Test rows unreadable before the baseline lock | 4 | tests/unit/test_splits.py::test_load_test_refuses_before_lock | retired by ADR 0009 (one held-out slice, no tuning or model selection) |
| R12 | Training mean baseline locked in its own commit; model RMSE compared with it | 4 | tests/model/test_baseline_lock.py::test_lock_holds_mean_baseline_rmse; tests/model/test_baseline_lock.py::test_model_rmse_is_compared_with_the_lock | done (baseline in reports/results/baseline_lock.json) |
| R13 | Fitted steps fit on training rows only | 4 | tests/unit/test_pipeline_fit.py::test_transforms_fit_on_training_rows_only | done |
| R14 | Each training run logs parameters, metrics and the model to MLflow and registers it under an alias | 4 | tests/integration/test_mlflow_tracking.py::test_run_logs_params_metrics_model | done |
| R15 | Model loads by alias only after its hash matches the pinned value | 5b | tests/test_verify_model.py::test_verify_then_load_by_alias_end_to_end; tests/integration/test_model_loading.py::test_load_production_model_end_to_end | done (loading code and tests; serving is stage 5b) |
| R16 | Prediction endpoint with request and response schemas; 422 on invalid input | 5b | tests/integration/test_contract_api.py::test_predict_schema_and_422 | done |
| R17 | API predictions equal the training pipeline's for a fixed input | 5b | tests/integration/test_serving_matches_training.py::test_serving_matches_training_features | done |
| R18 | API and its documentation state the historical replay scope | 5b | tests/integration/test_contract_api.py::test_openapi_states_historical_replay; tests/integration/test_contract_api.py::test_readme_states_scope_and_local_only | done |
| R19 | GitHub Actions retrains with `uv sync --locked` on Python 3.13 and logs to MLflow | 7 (required later) | tests/unit/test_workflow_file.py::test_workflow_uses_locked_sync | open |
| R20 | Prometheus metrics exposed by the API | 8 (required later) | tests/integration/test_metrics_endpoint.py::test_metrics_exposed | open |
| R21 | Grafana dashboard with at least one useful panel | 8 (required later) | tests/unit/test_dashboard_file.py::test_dashboard_has_panel | open |
| R22 | Evidently report on predictions or inputs, January reference against February current | 8 (required later) | tests/integration/test_evidently_report.py::test_report_written | open |
| R23 | Every port bound to 127.0.0.1; configuration only from the environment | all | tests/unit/test_bind_addresses.py::test_all_ports_loopback | done (API host and port; monitoring ports later) |
| R24 | No secrets in committed files | all | tests/unit/test_no_secrets.py::test_no_secrets_in_tracked_files | open |
| R25 | No local paths, usernames or secrets in tracked files or commit messages | 9 | tests/unit/test_public_files_clean.py::test_tracked_files_are_clean; commit messages checked by hand at the release review | open |
| O1 | Optional: baseline batch against a deliberately shifted batch, drift report interpreted | 8 (required later) | tests/integration/test_evidently_report.py::test_shifted_batch_flags_drift | optional |
| O2 | Optional: retraining triggered by meaningful drift; needs its own ADR first | 7, 8 (required later) | tests/unit/test_retrain_trigger.py::test_trigger_fires_only_above_threshold | optional |
| O3 | Optional: smoke tests for the API and the training entry point | 1, 5b | tests/smoke/test_entry_points.py::test_train_entry_point_runs; tests/smoke/test_api_predicts.py::test_api_predicts | done |
