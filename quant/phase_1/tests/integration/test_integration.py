import numpy as np
import pandas as pd

MODEL_TICKERS = ["NSEI", "RELIANCE.NS", "TCS.NS", "INFY.NS"]


def _group_head(df, n_rows):
    return df.groupby("ticker", group_keys=False).head(n_rows).reset_index(drop=True)


def _subset_tickers(df):
    return df[df["ticker"].isin(MODEL_TICKERS)].copy()


def test_full_pipeline_runs_without_error(split_module, feature_module, model_module, backtesting_module, synthetic_ohlcv):
    raw_df = synthetic_ohlcv.copy()
    splits = split_module.split_data(raw_df)
    assert len(splits) == 4 and all(not df.empty for df in splits), "Dalal split stage should return four non-empty DataFrames."

    full = pd.concat(splits, ignore_index=True).sort_values(["date", "ticker"]).reset_index(drop=True)
    full = full[~full["date"].isin(pd.to_datetime(feature_module.EXCLUDE_DATES))].copy()
    full = full[full["date"].dt.dayofweek < 5].copy()
    features = feature_module.create_all_features(full.reset_index(drop=True))
    train_f = features[
        (features["date"] >= pd.to_datetime(feature_module.TRAIN_START))
        & (features["date"] <= pd.to_datetime(feature_module.TRAIN_END))
    ].copy()
    val_f = features[
        (features["date"] >= pd.to_datetime(feature_module.VAL_START))
        & (features["date"] <= pd.to_datetime(feature_module.VAL_END))
    ].copy()
    test_f = features[
        (features["date"] >= pd.to_datetime(feature_module.TEST_START))
        & (features["date"] <= pd.to_datetime(feature_module.TEST_END))
    ].copy()
    feature_cols = [col for col in train_f.columns if col not in {"date", "ticker", "open", "high", "low", "close", "volume", "target_vol"}]
    assert len(feature_cols) >= 25 and not train_f[feature_cols].isna().all().any(), "Dalal feature engineering should create at least 25 features with no all-NaN feature columns."

    train_small = _group_head(_subset_tickers(train_f), 35)
    val_small = _group_head(_subset_tickers(val_f), 15)
    test_small = _group_head(_subset_tickers(test_f), 15)
    garch_results = model_module.train_garch(train_small, val_small, test_small)
    assert np.isfinite(garch_results[0]["rmse"]), "Dalal GARCH training should produce a finite train RMSE."

    harv_results = model_module.train_harv(train_small, val_small, test_small)
    assert np.isfinite(harv_results[0]["rmse"]), "Dalal HAR-V training should produce a finite train RMSE."

    lgbm_results = model_module.train_lightgbm(train_small, val_small, test_small)
    assert np.isfinite(lgbm_results[0]["rmse"]), "Dalal LightGBM training should produce a finite train RMSE."

    backtest_dates = sorted(test_f["date"].unique())[:10]
    backtest_slice = test_f[test_f["date"].isin(backtest_dates)].copy()
    backtest_slice = backtesting_module.add_predictions(backtest_slice, lgbm_results[3], feature_cols)
    portfolio_values, _, _, _ = backtesting_module.backtest_strategy(
        backtest_slice,
        backtesting_module.calculate_inverse_vol_weights,
        "Inverse-Vol",
        rebalance_freq="MS",
        initial_capital=backtesting_module.INITIAL_CAPITAL,
    )
    assert "portfolio_value" in portfolio_values.columns and (portfolio_values["portfolio_value"] > 0).all(), "Dalal backtesting should return a strictly positive portfolio_value series."

    final_value = portfolio_values["portfolio_value"].iloc[-1]
    assert np.isfinite(final_value) and final_value > 0, "Dalal full pipeline should finish with a positive finite final portfolio value."
