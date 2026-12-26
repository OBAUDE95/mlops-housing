"""
Export the champion model from the MLflow registry into a plain folder,
so it can be copied into the Docker image.

Run from the project folder with:
    uv run python -m mlops_housing.export_model
"""

import logging
import shutil
from pathlib import Path

import mlflow

from mlops_housing.config import load_config

log = logging.getLogger(__name__)


def main() -> None:
    cfg = load_config()
    # The registry lives in mlflow.db, so point MLflow at it
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])

    source = cfg["serving"]["model_uri"]              # models:/house-price-model@champion
    target = Path(cfg["serving"]["export_path"])      # models/champion

    # Start clean, so no files from an older champion are left behind
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)

    # Find the version with the champion label, and copy all its files into the target folder
    mlflow.artifacts.download_artifacts(artifact_uri=source, dst_path=str(target))
    log.info("Exported %s -> %s", source, target)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()