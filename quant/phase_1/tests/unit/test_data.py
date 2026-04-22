import pandas as pd

EXCLUDED_DATES = pd.to_datetime(
    ["2016-01-01", "2016-08-12", "2018-01-01", "2019-01-01", "2019-10-27", "2020-11-14"]
)


def _load_synthetic_ticker(split_module, monkeypatch, synthetic_ohlcv):
    sample = synthetic_ohlcv[synthetic_ohlcv["ticker"] == "NSEI"].copy()
    yahoo_style = sample.drop(columns=["ticker"]).rename(columns=str.title).reset_index(drop=True)

    def fake_exists(self):
        return self.name == "NSEI.csv"

    monkeypatch.setattr(split_module.Path, "exists", fake_exists)
    monkeypatch.setattr(split_module.pd, "read_csv", lambda _: yahoo_style.copy())
    return split_module.load_raw_data("NSEI")


def test_load_returns_dataframe(split_module, synthetic_ohlcv, monkeypatch):
    df = _load_synthetic_ticker(split_module, monkeypatch, synthetic_ohlcv)
    assert isinstance(df, pd.DataFrame) and not df.empty, "Dalal raw loader should return a non-empty DataFrame."


def test_required_columns_present(split_module, synthetic_ohlcv, monkeypatch):
    df = _load_synthetic_ticker(split_module, monkeypatch, synthetic_ohlcv)
    required = {"date", "ticker", "open", "high", "low", "close", "volume"}
    assert required.issubset(df.columns), "Dalal raw loader output should include the required OHLCV columns."


def test_load_preserves_ticker_label(split_module, synthetic_ohlcv, monkeypatch):
    df = _load_synthetic_ticker(split_module, monkeypatch, synthetic_ohlcv)
    assert set(df["ticker"].unique()) == {"NSEI"}, "Dalal raw loader should stamp the requested ticker on every loaded row."


def test_split_no_temporal_overlap(split_dfs):
    train, val, test, hold = split_dfs
    assert train["date"].max() < val["date"].min() < test["date"].min() < hold["date"].min(), "Dalal splits should be strictly ordered in time with no overlap."


def test_split_covers_all_rows(synthetic_ohlcv, split_dfs):
    split_rows = sum(len(df) for df in split_dfs)
    excluded_rows = synthetic_ohlcv["date"].isin(EXCLUDED_DATES).sum()
    assert split_rows + excluded_rows == len(synthetic_ohlcv), "Dalal splits should cover every row except the explicitly excluded bad dates."


def test_no_weekends_in_splits(split_dfs):
    weekend_rows = sum((df["date"].dt.dayofweek >= 5).sum() for df in split_dfs)
    assert weekend_rows == 0, "Dalal train/val/test/hold splits should contain only Monday-Friday trading days."


def test_exclude_bad_dates_removed(split_dfs):
    combined = pd.concat(split_dfs, ignore_index=True)
    assert not combined["date"].isin(EXCLUDED_DATES).any(), "Dalal split output should remove all configured bad dates."


def test_tickers_consistent_across_splits(split_dfs):
    ticker_sets = [set(df["ticker"].unique()) for df in split_dfs]
    assert all(tickers == ticker_sets[0] for tickers in ticker_sets[1:]), "Dalal train/val/test/hold splits should contain the same ticker set."
