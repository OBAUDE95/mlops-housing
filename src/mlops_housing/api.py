"""
Stage 5 + 7: the house price prediction API.

Loads the champion model once at startup, then serves predictions to callers
who send a valid API key. The model comes from the MLflow registry on your
laptop, or from the exported folder inside Docker (MODEL_URI=models/champion).

Stage 7: every prediction is also written to logs/predictions.jsonl
(one JSON object per line), so we can monitor the model and detect data drift.

Run from the project folder with:
    uv run uvicorn mlops_housing.api:app --reload
"""

# --- Imports: built-in Python modules first ---------------------------------------
import json  # turn the log record into one line of JSON
import logging  # the normal API logs and the prediction log
import secrets  # compare API keys safely (constant time)
import time  # stopwatch for loading time and latency
from contextlib import asynccontextmanager  # for the startup/shutdown "lifespan"
from datetime import datetime, timezone  # timestamps in UTC for the prediction log
from pathlib import Path  # the logs/ folder path

# --- Then installed packages -------------------------------------------------------
import mlflow  # loads the model (registry or folder)
import pandas as pd  # the model expects a DataFrame
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.security import APIKeyHeader  # reads the X-API-Key header
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# --- Then our own code ---------------------------------------------------------------
from mlops_housing.config import load_config

# --- Settings ------------------------------------------------------------------------
# Non-secret settings (which model, where MLflow is) come from config.yaml, as in
# the rest of the pipeline. Secrets (the API key) come from .env / the environment.
cfg = load_config()

# --- Logging -------------------------------------------------------------------------
# One consistent format for the normal API logs: time, level, which part of the app, message.
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("house_api")

# --- Prediction log: one JSON object per line, used later for drift monitoring -------
LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)                   # create logs/ if it doesn't exist yet

pred_log = logging.getLogger("house_api.predictions")
pred_log.setLevel(logging.INFO)
pred_log.propagate = False                     # write ONLY to the file, not also to the console
if not pred_log.handlers:                      # don't add the file handler twice (e.g. in tests)
    handler = logging.FileHandler(LOG_DIR / "predictions.jsonl", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(message)s"))   # just our JSON, no prefix
    pred_log.addHandler(handler)


class Settings(BaseSettings):
    api_key: SecretStr                         # required: no key, no app (never printed)
    docs_enabled: bool = True                  # set DOCS_ENABLED=false in production
    # Where to load the model from. Default: the registry champion (from config.yaml).
    # In Docker we set MODEL_URI=models/champion, the exported folder inside the image.
    model_uri: str = cfg["serving"]["model_uri"]
    model_config = SettingsConfigDict(env_file=".env")   # also read values from .env


settings = Settings()                          # reads the environment / .env once, at import

# Holds the loaded model so every request can use it
state: dict = {}


# --- Startup: load the model ONCE --------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Only a registry address ("models:/...") needs the MLflow database;
    # a plain folder (in Docker or CI) is loaded directly from disk.
    if settings.model_uri.startswith("models:/"):
        mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    start = time.perf_counter()                                     # start the stopwatch
    state["model"] = mlflow.pyfunc.load_model(settings.model_uri)
    log.info("Model loaded from %s in %.1f s", settings.model_uri, time.perf_counter() - start)
    yield                                                  # the API serves requests here
    state.clear()                                          # on shutdown, release the model


app = FastAPI(
    title="House price prediction API",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs" if settings.docs_enabled else None,      # hide /docs in production
    redoc_url="/redoc" if settings.docs_enabled else None,
)


# --- Security: the API key check -----------------------------------------------------------
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(key: str | None = Depends(api_key_header)) -> None:
    expected = settings.api_key.get_secret_value()
    # compare_digest takes the same time whether the key is right or wrong,
    # so attackers can't guess the key character by character from response times
    if key is None or not secrets.compare_digest(key, expected):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or invalid API key")


# --- Input and output models -------------------------------------------------------------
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


# --- Endpoints ------------------------------------------------------------------------------
@app.get("/health")
def health() -> dict:
    """Public: lets Docker and monitoring check the API is alive and the model is loaded."""
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/predict", response_model=Prediction, dependencies=[Depends(require_api_key)])
def predict(features: HouseFeatures) -> Prediction:
    """Protected: predict the median house value for one district."""
    start = time.perf_counter()                            # start the stopwatch
    df = pd.DataFrame([features.model_dump()])             # one row, columns = the 8 features
    value = float(state["model"].predict(df)[0])           # the model's prediction
    elapsed_ms = (time.perf_counter() - start) * 1000      # how long it took, in milliseconds

    # Normal API log: a short human-readable line (input highlights, output, speed)
    log.info("prediction=%.4f latency_ms=%.1f MedInc=%s HouseAge=%s",
             value, elapsed_ms, features.MedInc, features.HouseAge)

    # Prediction log (Stage 7): the FULL input and output as one JSON line,
    # used later to detect data drift. Never log the API key.
    pred_log.info(json.dumps({
        "timestamp": datetime.now(timezone.utc).isoformat(),   # when, in UTC
        "features": features.model_dump(),                     # all 8 inputs
        "prediction": round(value, 4),                         # the output
        "latency_ms": round(elapsed_ms, 1),                    # how fast
        "model_uri": settings.model_uri,                       # which model answered
    }))

    return Prediction(
        predicted_value=round(value, 4),
        predicted_price_usd=round(value * 100_000, 2),
        model_uri=settings.model_uri,
    )