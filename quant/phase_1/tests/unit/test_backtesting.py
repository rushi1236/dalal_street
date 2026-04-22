import pandas as pd


def _sample_df_day():
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01"] * 4),
            "ticker": ["NSEI", "RELIANCE.NS", "TCS.NS", "INFY.NS"],
            "close": [22000.0, 2500.0, 3800.0, 1500.0],
            "pred_vol": [0.010, 0.020, 0.030, 0.040],
        }
    )


def _price_slice(split_dfs):
    _, _, test, _ = split_dfs
    dates = sorted(test["date"].unique())[:10]
    price_slice = test[test["date"].isin(dates)].copy()
    stock_tickers = [ticker for ticker in sorted(price_slice["ticker"].unique()) if ticker != "NSEI"]
    vol_map = {ticker: 0.01 + idx * 0.002 for idx, ticker in enumerate(stock_tickers)}
    price_slice["pred_vol"] = price_slice["ticker"].map(vol_map).fillna(0.015)
    return price_slice


def test_equal_weight_sums_to_one(backtesting_module):
    weights = backtesting_module.calculate_equal_weights(_sample_df_day())
    assert abs(weights["weight"].sum() - 1.0) <= 1e-9, "Dalal equal-weight allocation should sum to 100%."


def test_inverse_vol_sums_to_one(backtesting_module):
    weights = backtesting_module.calculate_inverse_vol_weights(_sample_df_day())
    assert abs(weights["weight"].sum() - 1.0) <= 1e-9, "Dalal inverse-vol allocation should sum to 100%."


def test_inverse_vol_low_vol_gets_more(backtesting_module):
    weights = backtesting_module.calculate_inverse_vol_weights(_sample_df_day()).set_index("ticker")["weight"]
    assert weights["RELIANCE.NS"] > weights["TCS.NS"] > weights["INFY.NS"], "Dalal inverse-vol weighting should favor lower predicted volatility."


def test_momentum_high_vol_gets_more(backtesting_module):
    weights = backtesting_module.calculate_momentum_weights(_sample_df_day()).set_index("ticker")["weight"]
    assert weights["INFY.NS"] > weights["TCS.NS"] > weights["RELIANCE.NS"], "Dalal momentum weighting should favor higher predicted volatility."


def test_transaction_cost_applied(backtesting_module, split_dfs):
    portfolio_values, _, _, _ = backtesting_module.backtest_strategy(
        _price_slice(split_dfs),
        backtesting_module.calculate_inverse_vol_weights,
        "Inverse-Vol",
        rebalance_freq="MS",
        initial_capital=backtesting_module.INITIAL_CAPITAL,
    )
    assert portfolio_values["portfolio_value"].iloc[0] < backtesting_module.INITIAL_CAPITAL, "Dalal transaction costs should reduce portfolio value immediately after the first rebalance."


def test_no_negative_portfolio_value(backtesting_module, split_dfs):
    portfolio_values, _, _, _ = backtesting_module.backtest_strategy(
        _price_slice(split_dfs),
        backtesting_module.calculate_inverse_vol_weights,
        "Inverse-Vol",
        rebalance_freq="MS",
        initial_capital=backtesting_module.INITIAL_CAPITAL,
    )
    assert (portfolio_values["portfolio_value"] >= 0).all(), "Dalal portfolio value should never go negative during the simulation."


def test_nifty_excluded_from_dalal_portfolio(backtesting_module):
    tickers = set(backtesting_module.calculate_equal_weights(_sample_df_day())["ticker"])
    assert "NSEI" not in tickers, "Dalal portfolio construction should exclude the NSEI index from holdings."


def test_backtest_returns_weights_that_sum_to_one(backtesting_module, split_dfs):
    _, _, _, last_weights = backtesting_module.backtest_strategy(
        _price_slice(split_dfs),
        backtesting_module.calculate_inverse_vol_weights,
        "Inverse-Vol",
        rebalance_freq="MS",
        initial_capital=backtesting_module.INITIAL_CAPITAL,
    )
    assert abs(sum(last_weights.values()) - 1.0) <= 1e-9, "Dalal backtesting should rebalance to weights that sum to 100%."


def test_equal_weight_buy_hold_stays_positive(backtesting_module, split_dfs):
    portfolio_values, _, _, _ = backtesting_module.backtest_equal_weight_buy_hold(_price_slice(split_dfs))
    assert (portfolio_values["portfolio_value"] > 0).all(), "Dalal equal-weight buy-and-hold should keep portfolio value strictly positive."


def test_nifty_benchmark_stays_positive(backtesting_module, split_dfs):
    benchmark, _ = backtesting_module.get_nifty_benchmark(_price_slice(split_dfs), backtesting_module.INITIAL_CAPITAL)
    assert (benchmark["portfolio_value"] > 0).all(), "Dalal Nifty benchmark series should stay strictly positive."

