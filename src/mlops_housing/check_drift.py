"""
Stage 7: check whether recent API requests have drifted away from the training data.

Reference = the training data the model learned from (data/processed/train.csv).
Current   = the inputs people sent to /predict (logs/predictions.jsonl).

Outputs:
  - reports/drift_report.html : Evidently's full drift report, for humans to read
  - a console summary, and exit code 1 if an IMPORTANT feature drifted (for automation)

Run from the project folder with:
    uv run python -m mlops_housing.check_drift
"""

import json
import logging
import sys
from pathlib import Path

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset
from scipy.stats import ks_2samp

from mlops_housing.config import load_config

log = logging.getLogger(__name__)

# The 8 inputs the model uses (the same as the API's HouseFeatures)
FEATURES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
]


def load_reference(cfg: dict) -> pd.DataFrame:
    """The training data, features only (the target column is dropped)."""
    df = pd.read_csv(cfg["data"]["train_path"])
    return df[FEATURES]


def load_current(path: Path) -> pd.DataFrame:
    """Read the prediction log: one JSON object per line, keep only the inputs."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:                                   # skip empty lines
                rows.append(json.loads(line)["features"])
    return pd.DataFrame(rows, columns=FEATURES)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    mon = cfg["monitoring"]

    # 1. Is there anything to check yet?
    log_path = Path(mon["prediction_log"])
    if not log_path.exists():
        log.warning("No prediction log at %s yet: nothing to check", log_path)
        return

    reference = load_reference(cfg)
    current = load_current(log_path)
    log.info("Reference rows: %d | Current rows: %d", len(reference), len(current))

    if len(current) < mon["min_rows"]:
        log.warning("Only %d predictions logged; need at least %d for a reliable check",
                    len(current), mon["min_rows"])
        return

    # 2. Evidently: the full drift report (all 8 features, charts, chosen tests)
    schema = DataDefinition(numerical_columns=FEATURES)
    report = Report([DataDriftPreset()])
    result = report.run(
        Dataset.from_pandas(current, data_definition=schema),     # CURRENT first
        Dataset.from_pandas(reference, data_definition=schema),   # REFERENCE second
    )
    report_path = Path(mon["report_path"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    result.save_html(str(report_path))
    log.info("Evidently report saved to %s", report_path)

    # 3. The alarm: a simple KS check on the IMPORTANT features only
    drifted = []
    for col in mon["important_features"]:
        p_value = ks_2samp(reference[col], current[col]).pvalue
        status = "DRIFT" if p_value < mon["p_value_threshold"] else "ok"
        log.info("%-10s p=%.4f  %s", col, p_value, status)
        if p_value < mon["p_value_threshold"]:
            drifted.append(col)

    # 4. Exit code: 1 = drift in an important feature (a workflow can react to this)
    if drifted:
        log.warning("Drift detected in important features: %s", ", ".join(drifted))
        sys.exit(1)
    log.info("No drift in important features")


if __name__ == "__main__":
    main()