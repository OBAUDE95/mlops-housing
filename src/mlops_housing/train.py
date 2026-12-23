"""
Stage 3 training step.

Reads the train/test files, trains the model, evaluates it,
and saves the model and its scores.

Run from the project folder with:
    python -m mlops_housing.train
"""

import json                                   # Saving the scores as a JSON file
import logging                                # Recording what happens, with time and level
from pathlib import Path                      # File paths that work on Windows and Linux

import joblib                                 # Saving and loading the trained model
import pandas as pd                           # Reading the CSV files
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline         # Bundles preprocessing + model into one object
from sklearn.preprocessing import StandardScaler

from mlops_housing.config import load_config  # Our function that reads config.yaml

log = logging.getLogger(__name__)


def build_model(cfg: dict) -> Pipeline:
    """Create the (untrained) model from the settings in the config."""
    m = cfg["model"]                          # shortcut to the "model" group in config.yaml
    return Pipeline([
        # Step 1: scale the features. Trees don't strictly need it, but it shows
        # how preprocessing travels WITH the model (important when serving).
        ("scaler", StandardScaler()),
        # Step 2: the model. Every hyperparameter comes from the config.
        ("rf", RandomForestRegressor(
            n_estimators=m["n_estimators"],
            max_depth=m["max_depth"],
            random_state=cfg["seed"],         # same seed -> same trees every run
            n_jobs=-1,                        # use all CPU cores (speed only, not results)
        )),
    ])


def main() -> None:
    cfg = load_config()
    target = cfg["data"]["target"]            # "MedHouseVal", the column we predict

    # --- Load the files made by the split stage -------------------------
    train = pd.read_csv(cfg["data"]["train_path"])
    test = pd.read_csv(cfg["data"]["test_path"])

    # Features (X) = every column except the target; labels (y) = the target
    X_train, y_train = train.drop(columns=target), train[target]
    X_test, y_test = test.drop(columns=target), test[target]

    # --- Train ------------------------------------------------------------
    model = build_model(cfg)
    model.fit(X_train, y_train)
    log.info("Model trained on %s rows", len(X_train))

    # --- Evaluate on data the model has never seen ---------------------------
    preds = model.predict(X_test)
    metrics = {
        # Average error size, punishing big errors more. Our main metric: lower is better.
        "rmse": round(float(root_mean_squared_error(y_test, preds)), 4),
        # Average absolute error: easiest to explain ("off by X on average")
        "mae": round(float(mean_absolute_error(y_test, preds)), 4),
        # Share of price variation the model explains: 1.0 is perfect
        "r2": round(float(r2_score(y_test, preds)), 4),
    }
    log.info("Metrics: %s", metrics)

    # --- Save the model -----------------------------------------------------
    # The WHOLE pipeline (scaler + forest) goes into one file, so the API
    # later applies exactly the same preprocessing as training did.
    model_path = Path(cfg["model"]["output_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)   # create models/ if missing
    joblib.dump(model, model_path)
    log.info("Saved model -> %s", model_path)

    # --- Save the scores ----------------------------------------------------
    # As a file, not just a log line, so tools (DVC now, CI in Stage 6)
    # can read and compare them automatically.
    metrics_path = Path(cfg["metrics_path"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True) # create reports/ if missing
    metrics_path.write_text(json.dumps(metrics, indent=2))
    log.info("Saved metrics -> %s", metrics_path)


# Runs only when started directly: python -m mlops_housing.train
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()