"""
Data pipeline.

Step 1 (ingest): download the data, VALIDATE it, then save it unchanged as raw data.
Step 2 (split):  read the raw data and split it into train and test files.

Run from the project folder with:
    python -m mlops_housing.data            # both steps
    python -m mlops_housing.data ingest     # step 1 only
    python -m mlops_housing.data split      # step 2 only
"""

import logging
import sys
from pathlib import Path

import pandas as pd
import pandera.pandas as pa
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

from mlops_housing.config import load_config

log = logging.getLogger(__name__)

# What valid raw data must look like. strict=True rejects unexpected extra columns.
RAW_SCHEMA = pa.DataFrameSchema(
    {
        "MedInc":      pa.Column(float, pa.Check.gt(0)),
        "HouseAge":    pa.Column(float, pa.Check.in_range(1, 52)),
        "AveRooms":    pa.Column(float, pa.Check.gt(0)),
        "AveBedrms":   pa.Column(float, pa.Check.gt(0)),
        "Population":  pa.Column(float, pa.Check.ge(0)),
        "AveOccup":    pa.Column(float, pa.Check.gt(0)),
        "Latitude":    pa.Column(float, pa.Check.in_range(32, 42)),
        "Longitude":   pa.Column(float, pa.Check.in_range(-125, -114)),
        "MedHouseVal": pa.Column(float, pa.Check.in_range(0, 5.00001)),
    },
    strict=True,
)


def ingest(cfg: dict) -> None:
    """Download the dataset, validate it, and save it to raw_path."""
    raw = Path(cfg["data"]["raw_path"])
    log.debug("Raw data path: %s", raw)
    raw.parent.mkdir(parents=True, exist_ok=True)

    log.debug("Fetching California housing dataset...")
    df = fetch_california_housing(as_frame=True).frame

    # Check BEFORE saving. If anything is wrong, this raises an exception and
    # the script stops here: nothing is saved and split() never runs.
    RAW_SCHEMA.validate(df, lazy=True)
    log.info("Validation passed: %s rows, %s columns", len(df), df.shape[1])

    df.to_csv(raw, index=False)
    log.info("Saved raw data: %s rows -> %s", len(df), raw)


def split(cfg: dict) -> None:
    """Split the raw data into train and test files, using the seed for repeatability."""
    d = cfg["data"]
    if not Path(d["raw_path"]).exists():
        raise FileNotFoundError(
            f"{d['raw_path']} not found. Run the ingest step first: "
            "python -m mlops_housing.data ingest"
        )
    df = pd.read_csv(d["raw_path"])
    train, test = train_test_split(df, test_size=d["test_size"], random_state=cfg["seed"])
    Path(d["train_path"]).parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(d["train_path"], index=False)
    test.to_csv(d["test_path"], index=False)
    log.info("Train: %s rows | Test: %s rows", len(train), len(test))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()

    # Which step to run: the word typed after the command, or "all" if none.
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step in ("ingest", "all"):
        ingest(cfg)
    if step in ("split", "all"):
        split(cfg)