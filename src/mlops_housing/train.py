"""
Training step, with MLflow experiment tracking.

Reads the train/test files, trains the model, evaluates it,
saves the model and its scores, logs the run to MLflow, and saves
the run details for the register step.

Run from the project folder with:
    python -m mlops_housing.train
"""

import json
import logging
from pathlib import Path

import joblib
import mlflow                                 # experiment tracking
import mlflow.sklearn                         # MLflow's scikit-learn support
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from mlops_housing.config import load_config

log = logging.getLogger(__name__)


def build_model(cfg: dict) -> Pipeline:
    """Create the (untrained) model from the settings in the config."""
    m = cfg["model"]
    return Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestRegressor(
            n_estimators=m["n_estimators"],
            max_depth=m["max_depth"],
            random_state=cfg["seed"],
            n_jobs=-1,
        )),
    ])


def main() -> None:
    cfg = load_config()
    target = cfg["data"]["target"]

    # Tell MLflow where to store records, and which experiment this run belongs to
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    train = pd.read_csv(cfg["data"]["train_path"])
    test = pd.read_csv(cfg["data"]["test_path"])
    X_train, y_train = train.drop(columns=target), train[target]
    X_test, y_test = test.drop(columns=target), test[target]

    # Everything inside this "with" block is recorded as ONE run in MLflow
    with mlflow.start_run():

        # Log the settings used for this run
        mlflow.log_params({
            "n_estimators": cfg["model"]["n_estimators"],
            "max_depth": cfg["model"]["max_depth"],
            "seed": cfg["seed"],
            "test_size": cfg["data"]["test_size"],
        })

        # --- Train --------------------------------------------------------
        model = build_model(cfg)
        model.fit(X_train, y_train)
        log.info("Model trained on %s rows", len(X_train))

        # --- Evaluate -----------------------------------------------------
        preds = model.predict(X_test)
        metrics = {
            "rmse": round(float(root_mean_squared_error(y_test, preds)), 4),
            "mae": round(float(mean_absolute_error(y_test, preds)), 4),
            "r2": round(float(r2_score(y_test, preds)), 4),
        }
        log.info("Metrics: %s", metrics)

        # Log the scores for this run
        mlflow.log_metrics(metrics)

        # NEW (Stage 4): save the model in MLflow AND keep the information it returns
        # (model_info tells us where MLflow stored this model).
        model_info = mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=X_train.head(3),
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        # NEW (Stage 4): save the run details so the register step knows
        # WHICH model to register, and its score to compare with the champion.
        run_info = {
            "run_id": model_info.run_id,        # the MLflow run this model came from
            "model_uri": model_info.model_uri,  # MLflow's address for the logged model
            "rmse": metrics["rmse"],            # its score
        }
        run_info_path = Path(cfg["run_info_path"])
        run_info_path.parent.mkdir(parents=True, exist_ok=True)
        run_info_path.write_text(json.dumps(run_info, indent=2))
        log.info("Saved run info -> %s", run_info_path)

        # --- Save the model and scores as files (for DVC), as before --------
        model_path = Path(cfg["model"]["output_path"])
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_path)
        log.info("Saved model -> %s", model_path)

        metrics_path = Path(cfg["metrics_path"])
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics, indent=2))
        log.info("Saved metrics -> %s", metrics_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()