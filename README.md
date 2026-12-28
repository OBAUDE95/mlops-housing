# 🏠 House Price Prediction: End-to-End MLOps Project

[![CI](https://github.com/OBAUDE95/mlops-housing/actions/workflows/ci.yml/badge.svg)](https://github.com/OBAUDE95/mlops-housing/actions/workflows/ci.yml)

A production-style machine learning project that predicts California house prices.
It covers the full ML lifecycle: data versioning, experiment tracking, a model quality gate,
a model registry, a secure REST API, Docker, and CI on every pull request.

## What this project shows

| Area | Tools |
|---|---|
| Data versioning and pipeline | DVC |
| Data validation | pandera, pytest |
| Experiment tracking and model registry | MLflow |
| Model | scikit-learn (Random Forest) |
| Serving | FastAPI, Pydantic, API-key authentication |
| Packaging | uv (locked dependencies), Docker |
| Code quality | ruff, pytest |
| CI | GitHub Actions |

## Pipeline

```mermaid
flowchart LR
    A[Ingest] --> B[Split]
    B --> C[Train]
    C --> D[Evaluate<br/>quality gate]
    D --> E[Register<br/>champion]
    E --> F[Export]
    F --> G[FastAPI + Docker]
```

| Stage | What it does |
|---|---|
| **Ingest** | Downloads the California Housing dataset and validates it with a pandera schema |
| **Split** | Splits the data into train and test sets (80/20, fixed seed) |
| **Train** | Trains a Random Forest and logs parameters, metrics and the model to MLflow |
| **Evaluate** | Quality gate: the pipeline **fails** unless R² ≥ 0.75 and RMSE ≤ 0.60 |
| **Register** | Registers the model in the MLflow registry and gives it the `champion` alias |
| **Export** | Exports the champion model so the API can load it |

All stages are defined in `dvc.yaml` and run with one command: `dvc repro`.

## Model performance

| Metric | Value | Gate | Meaning |
|---|---|---|---|
| R² | **0.806** | ≥ 0.75 | The model explains about 81% of the variation in house prices |
| RMSE | **0.505** | ≤ 0.60 | Typical error of about $50,000 (bigger mistakes count more) |
| MAE | **0.327** | — | Average error of about $33,000 |

(Prices are in units of $100,000.)

## Run it locally (Windows CMD)

Requires [uv](https://docs.astral.sh/uv/) and Git.

```cmd
:: Get the code
git clone https://github.com/OBAUDE95/mlops-housing.git
cd mlops-housing

:: Install the exact dependency versions
uv sync

:: Build the whole pipeline: data -> model
uv run dvc repro

:: Run the tests
uv run pytest
```

## The API

Create a `.env` file in the project folder (never commit it):

```
API_KEY=choose-a-long-random-key
```

Start the API:

```cmd
uv run uvicorn mlops_housing.api:app --reload
```

| Endpoint | Auth | Description |
|---|---|---|
| `GET /health` | Public | Status and whether the model is loaded |
| `POST /predict` | `X-API-Key` header | Predicts the price of a house |

Example request body:

```json
{
  "MedInc": 8.3252,
  "HouseAge": 41,
  "AveRooms": 6.98,
  "AveBedrms": 1.02,
  "Population": 322,
  "AveOccup": 2.55,
  "Latitude": 37.88,
  "Longitude": -122.23
}
```

Example response:

```json
{
  "predicted_value": 4.2213,
  "predicted_price_usd": 422125.26,
  "model_uri": "models/champion"
}
```

## Run with Docker

```cmd
:: Build the pipeline first (the image includes the exported model)
uv run dvc repro

:: Build and run the image
docker build -t house-api .
docker run --rm -p 8000:8000 --env-file .env house-api
```

The container includes a health check and runs uvicorn with 2 workers.

## CI

Every pull request into `main` runs:

1. `uv sync --locked`: dependencies match the lock file
2. `ruff check`: code quality
3. `dvc repro`: rebuilds the full pipeline from scratch, including the quality gate
4. `pytest`: data and API tests
5. `docker build`: the image builds
6. Smoke test: the container starts and `/health` answers

## Project structure

```
├── .github/workflows/ci.yml   # CI pipeline
├── configs/config.yaml        # all settings in one place
├── src/mlops_housing/
│   ├── data.py                # ingest, validate, split
│   ├── train.py               # training + MLflow tracking
│   ├── evaluate.py            # quality gate
│   ├── register.py            # MLflow registry, champion alias
│   ├── export_model.py        # export the champion for serving
│   └── api.py                 # FastAPI app
├── tests/                     # data and API tests
├── dvc.yaml / dvc.lock        # pipeline definition and versions
├── Dockerfile
└── pyproject.toml / uv.lock   # dependencies
```

## Security

- Secrets live in `.env` (git-ignored) and in GitHub Secrets, never in the code.
- The API compares keys in constant time and never logs them.
- Interactive docs can be disabled in production with `DOCS_ENABLED=false`.

## Roadmap

- [ ] Branch protection on `main`
- [ ] Publish the Docker image automatically (CD)
- [ ] Prediction logging and data-drift monitoring
- [ ] Automated retraining

## Author

**Obaude Ayodeji Michael**