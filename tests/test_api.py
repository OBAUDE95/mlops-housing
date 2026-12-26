"""
Tests for the prediction API.

Needs the champion model in the local MLflow registry (run "dvc repro" first).
Run from the project folder with:  python -m pytest -v tests/test_api.py
"""

import os

# --- Test settings ---------------------------------------------------------------
# api.py runs Settings() the moment it's imported, and Settings() REQUIRES an API key.
# So we set a known, fake key FIRST, before importing the app.
# Tests never use your real key from .env.
os.environ["API_KEY"] = "test-key"

# These imports must come AFTER the line above, so the app sees the test key.
# "noqa: E402" tells ruff: "yes, this import is below other code on purpose".
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from mlops_housing.api import app  # noqa: E402

# --- Test data -------------------------------------------------------------------
# The header a real caller sends: the same fake key we set above
GOOD_KEY = {"X-API-Key": "test-key"}

# One valid district (the first row of the dataset): passes every HouseFeatures rule
VALID_HOUSE = {
    "MedInc": 8.3252, "HouseAge": 41.0, "AveRooms": 6.984127, "AveBedrms": 1.02381,
    "Population": 322.0, "AveOccup": 2.555556, "Latitude": 37.88, "Longitude": -122.23,
}


# --- The shared test client ----------------------------------------------------------
# A fixture is setup code that pytest runs for us and hands to any test that asks for it.
# scope="module": create it ONCE for this whole file, not once per test,
# so the model is loaded only once (loading takes a few seconds).
@pytest.fixture(scope="module")
def client():
    # "with" makes the TestClient run the app's lifespan:
    #   entering the block = startup (the champion model loads)
    #   leaving the block  = shutdown (the cleanup after yield runs)
    # Without "with", the model would never load and /predict would fail.
    with TestClient(app) as c:
        yield c          # hand the client to the tests; resume here after they all finish


# --- The tests ---------------------------------------------------------------------
# Each test asks for "client" as a parameter, and pytest passes in the fixture above.

def test_health_is_public_and_model_is_loaded(client):
    # /health needs no key, and should confirm the champion model loaded at startup
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_predict_requires_api_key(client):
    # No X-API-Key header: require_api_key must refuse the request
    assert client.post("/predict", json=VALID_HOUSE).status_code == 401


def test_predict_with_key_returns_a_sensible_price(client):
    # Correct key + valid house: should get a real prediction from the champion
    response = client.post("/predict", json=VALID_HOUSE, headers=GOOD_KEY)
    assert response.status_code == 200
    body = response.json()
    # We can't know the exact number (it depends on the trained model),
    # so we check it's in the valid range: this dataset's prices are 0 to 5 ($0 to $500,000)
    assert 0 < body["predicted_value"] <= 5.00001
    # The response must say which model answered (traceability)
    assert body["model_uri"] == "models:/house-price-model@champion"


def test_invalid_input_is_rejected(client):
    # Copy the valid house but break one rule: latitude 6.5 (Lagos) is outside California.
    # {**VALID_HOUSE, ...} makes a new dict with one value changed, leaving VALID_HOUSE intact.
    bad = {**VALID_HOUSE, "Latitude": 6.5}
    response = client.post("/predict", json=bad, headers=GOOD_KEY)
    # HouseFeatures must reject it before the model ever sees it
    assert response.status_code == 422