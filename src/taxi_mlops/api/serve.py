"""Run the service on the host and port from the settings."""

import uvicorn

from taxi_mlops import config


def run() -> None:
    uvicorn.run(
        "taxi_mlops.api.app:app",
        host=config.API_HOST,
        port=config.API_PORT,
    )


if __name__ == "__main__":
    run()
