# 🏠 House Price Prediction: End-to-End MLOps Project

[![CI](https://github.com/OBAUDE95/mlops-housing/actions/workflows/ci.yml/badge.svg)](https://github.com/OBAUDE95/mlops-housing/actions/workflows/ci.yml)

A production-style machine learning project that predicts California house prices.
It covers the full ML lifecycle: data versioning, experiment tracking, a model quality gate,
a model registry, a secure REST API, Docker, CI/CD, drift monitoring, retraining and Kubernetes.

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
| CI/CD | GitHub Actions, branch protection, images published to GHCR |
| Monitoring | Prediction logging (JSON Lines), data-drift detection with Evidently |
| Retraining | Manual GitHub Actions workflow with a quality gate and PR review |
| Orchestration | Kubernetes (Deployment, Service, Secret, probes) |

## The ML lifecycle

```mermaid
flowchart LR
    A[Ingest] --> B[Split]
    B --> C[Train]
    C --> D[Evaluate<br/>quality gate]
    D --> E[Register<br/>champion]
    E --> F[Export]
    F --> G[FastAPI + Docker]
    G --> H[CI/CD<br/>publish to GHCR]
    H --> I[Monitor<br/>drift]
    I --> J[Retrain]
    J --> C
```

| Stage | What it does |
|---|---|
| **Ingest** | Downloads the California Housing dataset and validates it with a pandera schema |
| **Split** | Splits the data into train and test sets (80/20, fixed seed) |
| **Train** | Trains a Random Forest and logs parameters, metrics and the model to MLflow |
| **Evaluate** | Quality gate: the pipeline **fails** unless R² ≥ 0.75 and RMSE ≤ 0.60 |
| **Register** | Registers the model in the MLflow registry and gives it the `champion` alias |
| **Export** | Exports the champion model so the API can load it |

All pipeline stages are defined in `dvc.yaml` and run with one command: `dvc repro`.
The pipeline is fully reproducible: CI rebuilds it from scratch on a clean machine and gets
identical scores.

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

Run the published image directly (no code or training needed):

```cmd
docker pull ghcr.io/obaude95/mlops-housing:latest
docker run --rm -p 8000:8000 --env-file .env ghcr.io/obaude95/mlops-housing:latest
```

Or build it yourself:

```cmd
:: Build the pipeline first (the image includes the exported model)
uv run dvc repro

:: Build and run the image
docker build -t house-api .
docker run --rm -p 8000:8000 --env-file .env house-api
```

The container includes a health check and runs uvicorn with 2 workers.

## CI/CD

Every pull request into `main` runs:

1. `uv sync --locked`: dependencies match the lock file
2. `ruff check`: code quality
3. `dvc repro`: rebuilds the full pipeline from scratch, including the quality gate
4. `pytest`: data and API tests
5. `docker build`: the image builds
6. Smoke test: the container starts and `/health` answers

After a merge into `main`, the same checks run again and the tested image is
**published to GHCR**, tagged `latest` and with the commit ID.
`main` is protected: every change goes through a pull request, and the CI check must pass.

## Monitoring and data drift

Every prediction is logged to `logs/predictions.jsonl` (inputs, output, latency and model).
A drift check compares recent requests with the training data:

```cmd
uv run python -m mlops_housing.check_drift
```

- Builds an **Evidently** drift report: `reports/drift_report.html`
- Runs a KS-test alarm on the model's **top 4 features** (84% of its importance:
  MedInc, AveOccup, Latitude, Longitude), and exits with code 1 if any of them drifted

Why both? Dataset-level drift can hide drift in a single important feature: in testing,
doubling income was flagged by the feature alarm while the overall dataset verdict said
"no drift" (2 of 8 columns).

A traffic simulator sends normal or drifted requests, to test the check:

```cmd
uv run python scripts/simulate_traffic.py normal
uv run python scripts/simulate_traffic.py drift
```

## Retraining

The **Retrain** workflow (Actions → Retrain → Run workflow) takes the number of trees and
the tree depth as inputs. It rebuilds the pipeline with the quality gate and, if the new
model passes, opens a pull request with the new scores for a human to review.
A weak model never reaches a pull request.

## Kubernetes

Manifests are in `k8s/`: a Deployment (readiness and liveness probes on `/health`,
resource limits, the API key from a Secret) and a Service.

```cmd
:: Give the cluster the API key (stored as a Kubernetes Secret, never in a file)
kubectl create secret generic house-api-secret --from-env-file=.env

:: Start the API and its Service
kubectl apply -f k8s/

:: Reach it from your laptop
kubectl port-forward service/house-api 8080:80
```

## Project structure

```
├── .github/workflows/
│   ├── ci.yml                 # CI/CD: checks on every PR, publish on merge
│   └── retrain.yml            # manual retraining that opens a PR
├── configs/config.yaml        # all settings in one place
├── k8s/                       # Kubernetes Deployment and Service
├── scripts/simulate_traffic.py  # send normal or drifted test traffic
├── src/mlops_housing/
│   ├── data.py                # ingest, validate, split
│   ├── train.py               # training + MLflow tracking
│   ├── evaluate.py            # quality gate
│   ├── register.py            # MLflow registry, champion alias
│   ├── export_model.py        # export the champion for serving
│   ├── api.py                 # FastAPI app + prediction logging
│   └── check_drift.py         # Evidently report + feature drift alarm
├── tests/                     # data and API tests
├── dvc.yaml / dvc.lock        # pipeline definition and versions
├── Dockerfile
└── pyproject.toml / uv.lock   # dependencies
```

## Security

- Secrets live in `.env` (git-ignored), GitHub Secrets and Kubernetes Secrets, never in code or images.
- The API compares keys in constant time and never logs them.
- Interactive docs can be disabled in production with `DOCS_ENABLED=false`.
- `main` is protected by a ruleset: no direct pushes, no force pushes, CI must pass.

## Roadmap

- [x] Branch protection on `main`
- [x] Publish the Docker image automatically (CD)
- [x] Prediction logging and data-drift monitoring
- [x] Retraining workflow with a quality gate and PR review
- [x] Kubernetes manifests
- [ ] Smaller model and image (tune `max_depth`)
- [ ] Deploy to a cloud provider with a public URL
- [ ] Store DVC data and MLflow runs in the cloud

## Author

**Obaude Ayodeji Michael**