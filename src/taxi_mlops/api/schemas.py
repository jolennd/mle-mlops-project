"""Request and response schemas. Bounds follow ADR 0010."""

from pydantic import BaseModel, ConfigDict, Field

MIN_ZONE = 1
MAX_ZONE = 265
MIN_DISTANCE = 0.1
MAX_DISTANCE = 100.0
MAX_TRIPS = 1000


class Trip(BaseModel):
    """One completed trip. Extra fields and wrong types are rejected."""

    model_config = ConfigDict(extra="forbid", strict=True)

    PULocationID: int = Field(
        ge=MIN_ZONE,
        le=MAX_ZONE,
        description="Pickup taxi zone ID, an integer from 1 to 265 inclusive.",
    )
    DOLocationID: int = Field(
        ge=MIN_ZONE,
        le=MAX_ZONE,
        description="Drop-off taxi zone ID, an integer from 1 to 265 inclusive.",
    )
    trip_distance: float = Field(
        ge=MIN_DISTANCE,
        le=MAX_DISTANCE,
        description=(
            "Taximeter distance in miles, measured during the trip, "
            "from 0.1 to 100 inclusive."
        ),
    )


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    trips: list[Trip] = Field(
        min_length=1,
        max_length=MAX_TRIPS,
        description="Between 1 and 1000 completed trips.",
    )


class PredictResponse(BaseModel):
    predictions: list[float] = Field(description="Predicted duration in minutes.")
    model_alias: str
    model_version: str
    model_sha256: str
