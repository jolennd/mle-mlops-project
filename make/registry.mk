# MLflow tracking and registry server for local work. It owns the model store and the artifact
# folder. Host, port and stores come from .env. The host must stay on the loopback address.
.PHONY: mlflow-server
mlflow-server:
	uv run mlflow server --host $(MLFLOW_HOST) --port $(MLFLOW_PORT) --backend-store-uri $(MLFLOW_BACKEND_STORE_URI) --artifacts-destination $(MLFLOW_ARTIFACTS_DESTINATION) --serve-artifacts
