"""
Stage 5: the house price prediction API.

Loads the champion model once at startup, then serves predictions to callers
who send a valid API key. The model comes from the MLflow registry on your
laptop, or from the exported folder inside Docker (MODEL_URI=models/champion).

Run from the project folder with:
    uv run uvicorn mlops_housing.api:app --reload
"""

import logging
import secrets
import time
from contextlib import asynccontextmanager

import mlflow
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from mlops_housing.config import load_config

# --- Settings --------------------------------------------------------------------
# Non-secret settings (which model, where MLflow is) come from config.yaml, as in
# the rest of the pipeline. Secrets (the API key) come from .env / the environment.
cfg = load_config()

# --- Logging ---------------------------------------------------------------------
# One consistent format: time, level, which part of the app, message.
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("house_api")


class Settings(BaseSettings):
    api_key: SecretStr                           # required: no key, no app
    docs_enabled: bool = True                    # set DOCS_ENABLED=false in production
    # Where to load the model from. Default: the registry champion (from config.yaml).
    # In Docker we set MODEL_URI=models/champion, the exported folder inside the image.
    model_uri: str = cfg["serving"]["model_uri"]
    model_config = SettingsConfigDict(env_file=".env")


settings = Settings()

# Holds the loaded model so every request can use it
state: dict = {}


# --- Startup: load the model ONCE ----------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Only a registry address ("models:/...") needs the MLflow database;
    # a plain folder (in Docker) is loaded directly from disk.
    if settings.model_uri.startswith("models:/"):
        mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    start = time.perf_counter()                                     # start the stopwatch
    state["model"] = mlflow.pyfunc.load_model(settings.model_uri)
    log.info("Model loaded from %s in %.1f s", settings.model_uri, time.perf_counter() - start)
    yield                                                  # the API serves requests here
    state.clear()                                          # on shutdown, release it


app = FastAPI(
    title="House price prediction API",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs" if settings.docs_enabled else None,
    redoc_url="/redoc" if settings.docs_enabled else None,
)


# --- Security: the API key check ---------------------------------------------------
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(key: str | None = Depends(api_key_header)) -> None:
    expected = settings.api_key.get_secret_value()
    if key is None or not secrets.compare_digest(key, expected):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or invalid API key")


# --- Input and output models -----------------------------------------------------
class HouseFeatures(BaseModel):
    """The 8 features the model was trained on, with the same rules as the pandera schema."""

    MedInc: float = Field(gt=0, description="Median income in the district ($10,000s)")
    HouseAge: float = Field(ge=1, le=52, description="Median house age (years)")
    AveRooms: float = Field(gt=0, description="Average rooms per household")
    AveBedrms: float = Field(gt=0, description="Average bedrooms per household")
    Population: float = Field(ge=0, description="District population")
    AveOccup: float = Field(gt=0, description="Average people per household")
    Latitude: float = Field(ge=32, le=42, description="Latitude (inside California)")
    Longitude: float = Field(ge=-125, le=-114, description="Longitude (inside California)")

    # Example shown on /docs, so the endpoint can be tried with one click
    model_config = {
        "json_schema_extra": {
            "examples": [{
                "MedInc": 8.3252, "HouseAge": 41.0, "AveRooms": 6.984127,
                "AveBedrms": 1.02381, "Population": 322.0, "AveOccup": 2.555556,
                "Latitude": 37.88, "Longitude": -122.23,
            }]
        }
    }


class Prediction(BaseModel):
    predicted_value: float        # in the model's units ($100,000s)
    predicted_price_usd: float    # converted to dollars
    model_uri: str                # which model answered, for traceability


# --- Endpoints -------------------------------------------------------------------
@app.get("/health")
def health() -> dict:
    """Public: lets Docker and monitoring check the API is alive and the model is loaded."""
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/predict", response_model=Prediction, dependencies=[Depends(require_api_key)])
def predict(features: HouseFeatures) -> Prediction:
    """Protected: predict the median house value for one district."""
    start = time.perf_counter()                            # start the stopwatch
    df = pd.DataFrame([features.model_dump()])
    value = float(state["model"].predict(df)[0])
    elapsed_ms = (time.perf_counter() - start) * 1000      # how long it took, in milliseconds
    # One line per prediction: the input highlights, the output, and how long it took
    log.info("prediction=%.4f latency_ms=%.1f MedInc=%s HouseAge=%s",
             value, elapsed_ms, features.MedInc, features.HouseAge)
    return Prediction(
        predicted_value=round(value, 4),
        predicted_price_usd=round(value * 100_000, 2),
        model_uri=settings.model_uri,
    )