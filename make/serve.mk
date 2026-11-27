# Local prediction service. Host and port come only from the settings (API_HOST, API_PORT).
.PHONY: serve
serve:
	uv run python -m taxi_mlops.api.serve
