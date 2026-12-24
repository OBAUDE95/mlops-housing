"""
Stage 4 registration step.

If the quality gate passed, registers the newly trained model in the MLflow
Model Registry. If it's better than the current champion (or there is no
champion yet), moves the "champion" label to it.

Run from the project folder with:
    python -m mlops_housing.register
"""

import json
import logging
import sys
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from mlops_housing.config import load_config

log = logging.getLogger(__name__)

CHAMPION = "champion"   # the alias that marks the production model


def get_champion_rmse(client: MlflowClient, name: str) -> float | None:
    """Return the current champion's RMSE, or None if there is no champion yet."""
    try:
        champion = client.get_model_version_by_alias(name, CHAMPION)
    except MlflowException:
        return None                        # no model has the champion label yet
    return float(champion.tags["rmse"])   # we store each version's RMSE as a tag (below)


def main() -> None:
    cfg = load_config()
    name = cfg["registry"]["model_name"]

    # Use the same MLflow logbook as training
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    client = MlflowClient()

    # --- 1. Only approved models may be registered --------------------------
    decision = json.loads(Path(cfg["evaluation"]["output_path"]).read_text())
    if not decision["passed"]:
        log.error("Quality gate did not pass. Refusing to register this model.")
        sys.exit(1)

    # --- 2. Register the new model as a new version ---------------------------
    run_info = json.loads(Path(cfg["run_info_path"]).read_text())
    new_rmse = run_info["rmse"]
    version = mlflow.register_model(run_info["model_uri"], name)
    log.info("Registered %s version %s (rmse %s)", name, version.version, new_rmse)

    # Store the score on the version, so future runs can compare against it
    client.set_model_version_tag(name, version.version, "rmse", str(new_rmse))

    # --- 3. Decide whether it becomes the champion ----------------------------
    champion_rmse = get_champion_rmse(client, name)
    if champion_rmse is None:
        promote, reason = True, "no champion yet"
    elif new_rmse < champion_rmse:
        promote, reason = True, f"rmse {new_rmse} beats champion {champion_rmse}"
    else:
        promote, reason = False, f"rmse {new_rmse} does not beat champion {champion_rmse}"

    if promote:
        # Move the "champion" label to this version: it's now the production model
        client.set_registered_model_alias(name, CHAMPION, version.version)
        log.info("Version %s is the new champion (%s)", version.version, reason)
    else:
        log.info("Champion unchanged (%s)", reason)

    # --- 4. Record what happened ----------------------------------------------
    record = {
        "model_name": name,
        "version": version.version,
        "rmse": new_rmse,
        "promoted_to_champion": promote,
        "reason": reason,
    }
    out = Path(cfg["registry"]["output_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()