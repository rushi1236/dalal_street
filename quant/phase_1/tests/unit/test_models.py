import numpy as np
import pandas as pd
import pytest

EXCLUDE_COLS = {"date", "ticker", "open", "high", "low", "close", "volume", "target_vol"}
MODEL_TICKERS = ["NSEI", "RELIANCE.NS", "TCS.NS", "INFY.NS"]
pytestmark = pytest.mark.filterwarnings("ignore:.*fillna with 'method' is deprecated.*:FutureWarning")


def _feature_columns(df):
    return [col for col in df.columns if col not in EXCLUDE_COLS]


def _ticker_subset(df):
    return df[df["ticker"].isin(MODEL_TICKERS)].copy()


def _group_head(df, n_rows):
    return df.groupby("ticker", group_keys=False).head(n_rows).reset_index(drop=True)


def _small_model_splits(feature_splits):
    train, val, test, _ = feature_splits
    train = _group_head(_ticker_subset(train), 35)
    val = _group_head(_ticker_subset(val), 15)
    test = _group_head(_ticker_subset(test), 15)
    return train, val, test


def _persistent_target_splits(feature_splits):
    def rewrite(df):
        out = df.copy()
        out["target_vol"] = (
            0.45 * out["rv_daily"].fillna(0)
            + 0.35 * out["rv_weekly"].fillna(out["rv_daily"].fillna(0))
            + 0.20 * out["rv_monthly"].fillna(out["rv_weekly"].fillna(0))
            + 1e-6
        )
        return out

    return tuple(rewrite(df) for df in _small_model_splits(feature_splits))


@pytest.fixture(scope="module")
def model_splits(feature_splits):
    return _small_model_splits(feature_splits)


@pytest.fixture(scope="module")
def garch_output(model_module, model_splits):
    return model_module.train_garch(*model_splits)


@pytest.fixture(scope="module")
def lightgbm_output(model_module, model_splits):
    return model_module.train_lightgbm(*model_splits)


def test_feature_count(feature_df):
    assert len(_feature_columns(feature_df)) >= 25, "Dalal feature engineering should create at least 25 usable features."


def test_target_is_positive(feature_df):
    assert feature_df["target_vol"].dropna().ge(0).all(), "Dalal target_vol should be non-negative wherever it is defined."


def test_no_lookahead_bias(feature_df, feature_module, split_dfs):
    train, val, test, hold = split_dfs
    raw_full = pd.concat([train, val, test, hold], ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
    raw_full = raw_full[~raw_full["date"].isin(pd.to_datetime(feature_module.EXCLUDE_DATES))].copy()
    raw_full = raw_full[raw_full["date"].dt.dayofweek < 5].copy()
    raw_full["raw_log_return"] = raw_full.groupby("ticker")["close"].transform(lambda s: np.log(s / s.shift(1)))
    raw_full["expected_target"] = raw_full.groupby("ticker")["raw_log_return"].shift(-1).abs()
    merged = feature_df.merge(raw_full[["date", "ticker", "expected_target"]], on=["date", "ticker"], how="left")
    mask = merged["target_vol"].notna()
    assert np.allclose(merged.loc[mask, "target_vol"], merged.loc[mask, "expected_target"], equal_nan=False), "Dalal target_vol should equal the next-day absolute raw log return within each ticker."


def test_har_features_present(feature_df):
    required = {"rv_daily", "rv_weekly", "rv_monthly"}
    assert required.issubset(feature_df.columns), "Dalal HAR-V features should include daily, weekly, and monthly realized variance columns."


def test_calendar_features_present(feature_df):
    required = {"day_of_week", "month"}
    assert required.issubset(feature_df.columns), "Dalal calendar features should include day_of_week and month."


def test_lag_features_present(feature_df):
    required = {"vol_lag1", "vol_lag5", "vol_lag22"}
    assert required.issubset(feature_df.columns), "Dalal lag features should include 1-day, 5-day, and 22-day volatility lags."


def test_no_infinite_values(feature_df):
    numeric = feature_df.select_dtypes(include=[np.number])
    assert not np.isinf(numeric.to_numpy()).any(), "Dalal feature columns should not contain infinite values."


def test_garch_returns_metrics_dict(garch_output):
    train_metrics = garch_output[0]
    assert {"rmse", "mae", "qlike"}.issubset(train_metrics), "Dalal GARCH training should return RMSE, MAE, and QLIKE metrics."


def test_harv_coefficients_positive(model_module, feature_splits):
    _, _, _, model = model_module.train_harv(*_persistent_target_splits(feature_splits))
    assert np.all(model.coef_ > 0), "Dalal HAR-V coefficients should stay positive on persistent synthetic volatility data."


def test_lightgbm_predictions_nonneg(lightgbm_output, model_splits):
    _, _, _, model, _ = lightgbm_output
    feature_cols = _feature_columns(model_splits[0])
    preds = model.predict(model_splits[2][feature_cols].fillna(0))
    assert np.all(preds >= 0), "Dalal LightGBM predictions should be non-negative on held-out synthetic features."


def test_qlike_loss_finite(model_module):
    qlike = model_module.qlike_loss(np.array([0.01, 0.02, 0.03]), np.array([0.011, 0.019, 0.031]))
    assert np.isfinite(qlike), "Dalal qlike_loss should return a finite scalar for valid positive inputs."


def test_evaluate_model_keys(model_module):
    metrics = model_module.evaluate_model(np.array([0.01, 0.02]), np.array([0.011, 0.019]), "test")
    assert {"rmse", "mae", "qlike"}.issubset(metrics), "Dalal evaluate_model should expose RMSE, MAE, and QLIKE metrics."
