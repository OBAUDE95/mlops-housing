"""
Stage 7: send test traffic to the running API, to fill the prediction log.

Usage (with the API running on http://localhost:8000):
    uv run python scripts/simulate_traffic.py normal    # 200 real houses from the test set
    uv run python scripts/simulate_traffic.py drift     # 200 houses with income doubled
"""

import sys

import httpx
import pandas as pd

API_URL = "http://localhost:8000/predict"
FEATURES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
]


def read_api_key(path: str = ".env") -> str:
    """Read API_KEY from .env without printing it."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("API_KEY="):
                return line.strip().split("=", 1)[1]
    raise SystemExit("API_KEY not found in .env")


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "normal"

    # 200 random houses from the test set (same population as training, but unseen)
    houses = pd.read_csv("data/processed/test.csv")[FEATURES].sample(n=200, random_state=1)

    if mode == "drift":
        # Simulate a richer area: double the income, keep it inside the API's valid range
        houses["MedInc"] = (houses["MedInc"] * 2).clip(upper=15)
    elif mode != "normal":
        raise SystemExit("Mode must be 'normal' or 'drift'")

    headers = {"X-API-Key": read_api_key()}
    ok = 0
    with httpx.Client(timeout=10) as client:
        for house in houses.to_dict(orient="records"):
            response = client.post(API_URL, json=house, headers=headers)
            if response.status_code == 200:
                ok += 1
    print(f"Sent {len(houses)} '{mode}' requests: {ok} succeeded")


if __name__ == "__main__":
    main()