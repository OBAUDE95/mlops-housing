"""Data validation tests. Run with: python -m pytest"""

import pandas as pd

from mlops_housing.config import load_config

cfg = load_config()
TARGET = cfg["data"]["target"]

raw = pd.read_csv(cfg["data"]["raw_path"])
train = pd.read_csv(cfg["data"]["train_path"])
test = pd.read_csv(cfg["data"]["test_path"])


def test_no_rows_lost():
    assert len(train) + len(test) == len(raw)


def test_test_size_matches_config():
    assert abs(len(test) / len(raw) - cfg["data"]["test_size"]) < 0.01


def test_target_has_no_missing_values():
    assert train[TARGET].notna().all()
    assert test[TARGET].notna().all()


def test_target_values_are_in_valid_range():
    assert (train[TARGET] > 0).all()
    assert (train[TARGET] <= 5.00001).all()