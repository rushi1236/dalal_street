"""
Shared fixtures for Dalal Street Phase 1 tests.
All fixtures use synthetic in-memory data and safe module imports.
"""

import importlib
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

warnings.filterwarnings(
    "ignore",
    message="Series.fillna with 'method' is deprecated",
    category=FutureWarning,
)

ASSETS = [
    "NSEI",
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "HINDUNILVR.NS",
    "AXISBANK.NS",
    "KOTAKBANK.NS",
    "SBIN.NS",
    "BHARTIARTL.NS",
    "ASIANPAINT.NS",
    "MARUTI.NS",
    "TITAN.NS",
    "LT.NS",
    "WIPRO.NS",
]


def _import_project_module(module_name: str):
    original_mkdir = Path.mkdir

    def safe_mkdir(self, mode=0o777, parents=False, exist_ok=False):
        try:
            return original_mkdir(self, mode=mode, parents=parents, exist_ok=exist_ok)
        except OSError:
            return None

    Path.mkdir = safe_mkdir
    try:
        sys.modules.pop(module_name, None)
        return importlib.import_module(module_name)
    finally:
        Path.mkdir = original_mkdir


@pytest.fixture(scope="session")
def split_module():
    return _import_project_module("train_test_split")


@pytest.fixture(scope="session")
def feature_module():
    return _import_project_module("feature_engineering_v2")


@pytest.fixture(scope="session")
def model_module():
    return _import_project_module("model_training_v2")


@pytest.fixture(scope="session")
def backtesting_module():
    return _import_project_module("backtesting")


@pytest.fixture(scope="session")
def synthetic_ohlcv():
    """Synthetic daily OHLCV for all 16 assets across the full source split horizon."""
    rng = np.random.default_rng(7)
    base_dates = pd.bdate_range("2015-01-05", "2025-02-28")
    frames = []

    for idx, asset in enumerate(ASSETS):
        base_price = 500.0 + idx * 30.0
        price = base_price * np.exp(np.cumsum(rng.normal(0, 0.015, len(base_dates))))
        frames.append(
            pd.DataFrame(
                {
                    "date": base_dates,
                    "ticker": asset,
                    "open": price * 0.998,
                    "high": price * 1.004,
                    "low": price * 0.996,
                    "close": price,
                    "volume": np.abs(rng.normal(2_000_000, 500_000, len(base_dates))),
                }
            )
        )

    return pd.concat(frames, ignore_index=True).sort_values(["date", "ticker"]).reset_index(drop=True)


@pytest.fixture(scope="session")
def split_dfs(split_module, synthetic_ohlcv):
    """Chronological train/validation/test/hold splits built with the source splitter."""
    return split_module.split_data(synthetic_ohlcv.copy())


@pytest.fixture(scope="session")
def feature_df(feature_module, split_dfs):
    """Full-pipeline feature DataFrame built from cleaned synthetic data."""
    train, val, test, hold = split_dfs
    full = pd.concat([train, val, test, hold], ignore_index=True).sort_values(["date", "ticker"])
    full = full[~full["date"].isin(pd.to_datetime(feature_module.EXCLUDE_DATES))].copy()
    full = full[full["date"].dt.dayofweek < 5].copy()
    return feature_module.create_all_features(full.reset_index(drop=True))


@pytest.fixture(scope="session")
def feature_splits(feature_module, feature_df):
    """Feature-engineered train/validation/test/hold splits."""
    train = feature_df[
        (feature_df["date"] >= pd.to_datetime(feature_module.TRAIN_START))
        & (feature_df["date"] <= pd.to_datetime(feature_module.TRAIN_END))
    ].copy()
    val = feature_df[
        (feature_df["date"] >= pd.to_datetime(feature_module.VAL_START))
        & (feature_df["date"] <= pd.to_datetime(feature_module.VAL_END))
    ].copy()
    test = feature_df[
        (feature_df["date"] >= pd.to_datetime(feature_module.TEST_START))
        & (feature_df["date"] <= pd.to_datetime(feature_module.TEST_END))
    ].copy()
    hold = feature_df[
        (feature_df["date"] >= pd.to_datetime(feature_module.HOLDOUT_START))
        & (feature_df["date"] <= pd.to_datetime(feature_module.HOLDOUT_END))
    ].copy()
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True), hold.reset_index(drop=True)
