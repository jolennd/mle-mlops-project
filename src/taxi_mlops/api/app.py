"""The prediction service. The model is verified and loaded once at startup."""

from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response

from taxi_mlops import config, model
from taxi_mlops.api.metrics import Metrics, MetricsMiddleware
from taxi_mlops.api.schemas import PredictRequest, PredictResponse

TITLE = "Taxi trip duration service"
DESCRIPTION = (
    "Predicts the duration of completed trips. trip_distance is the taximeter "
    "distance measured during the trip, so this service replays completed trips "
    "and is not a pickup-time estimator. This is a local service: it must never "
    "be exposed beyond this laptop."
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # A verification failure raises here, so the app refuses to start.
    loaded, sha = model.load_production_model()
    app.state.model = loaded
    app.state.sha256 = sha
    app.state.version = str(model.read_lock()["version"])
    yield


def create_app() -> FastAPI:
    app = FastAPI(title=TITLE, description=DESCRIPTION, version="1", lifespan=lifespan)
    app.state.metrics = Metrics()
    app.add_middleware(MetricsMiddleware, metrics=app.state.metrics)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/metrics", include_in_schema=False)
    def metrics(request: Request) -> Response:
        return request.app.state.metrics.render()

    @app.post("/predict", response_model=PredictResponse)
    def predict(body: PredictRequest, request: Request) -> PredictResponse:
        state = request.app.state
        frame = pd.DataFrame([t.model_dump() for t in body.trips])
        try:
            values = model._predict_values(state.model, frame)
        except Exception:  # noqa: BLE001
            raise HTTPException(status_code=500, detail="Prediction failed.") from None
        state.metrics.observe_predictions(values)
        return PredictResponse(
            predictions=values,
            model_alias=config.MODEL_ALIAS,
            model_version=state.version,
            model_sha256=state.sha256,
        )

    return app


app = create_app()
