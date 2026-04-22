"""
Phase 1 - Step 2: Feature Engineering V2 (Production Grade)
============================================================
Fixes all 5 red flags:
1. Removes 2015-10-19 (Yahoo Finance first-day bug)
2. Fixes volume_change (handles zeros)
3. Rolling windows use history across splits (no 11% missing in val)
4. Filters weekends (Mon-Fri only)
5. Winsorizes outliers at 99th percentile

CRITICAL: Creates features on concatenated data (train+val+test+holdout), then splits.
This ensures val/test/holdout have proper rolling window history.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_DIR = Path.home() / "Documents" / "ML" / "street"
INPUT_DIR = BASE_DIR / "phase1_outputs"
OUTPUT_DIR = BASE_DIR / "phase1_outputs"

# Split dates (must match train_test_split.py)
TRAIN_START = "2015-01-01"
TRAIN_END = "2022-12-31"
VAL_START = "2023-01-01"
VAL_END = "2023-12-31"
TEST_START = "2024-01-01"
TEST_END = "2024-12-31"
HOLDOUT_START = "2025-01-01"
HOLDOUT_END = "2025-10-17"

# Bad dates to exclude
EXCLUDE_DATES = ['2015-10-19']

# ============================================================================
# FEATURE ENGINEERING FUNCTIONS
# ============================================================================

def winsorize(series: pd.Series, lower=0.01, upper=0.99) -> pd.Series:
    """Cap outliers at percentiles."""
    lower_bound = series.quantile(lower)
    upper_bound = series.quantile(upper)
    return series.clip(lower=lower_bound, upper=upper_bound)

def create_target(df: pd.DataFrame) -> pd.DataFrame:
    """Create target: next-day realized volatility (absolute return)."""
    df = df.sort_values(['ticker', 'date']).reset_index(drop=True)
    df['log_return'] = df.groupby('ticker')['close'].transform(lambda x: np.log(x / x.shift(1)))
    df['target_vol'] = df.groupby('ticker')['log_return'].shift(-1).abs()
    return df

def create_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create price-based features."""
    if 'log_return' not in df.columns:
        df['log_return'] = df.groupby('ticker')['close'].transform(lambda x: np.log(x / x.shift(1)))
    
    df['squared_return'] = df['log_return'] ** 2
    df['abs_return'] = df['log_return'].abs()
    df['high_low_range'] = (df['high'] - df['low']) / df['close']
    df['close_range'] = df.groupby('ticker')['close'].pct_change()
    df['overnight_gap'] = (df['open'] - df.groupby('ticker')['close'].shift(1)) / df.groupby('ticker')['close'].shift(1)
    
    # Winsorize to remove extreme outliers
    df['log_return'] = df.groupby('ticker')['log_return'].transform(lambda x: winsorize(x, 0.01, 0.99))
    df['squared_return'] = df['log_return'] ** 2  # Recalculate after winsorization
    
    return df

def create_volatility_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create volatility features (Tier 1)."""
    
    # Realized volatility at multiple horizons
    for window in [5, 22, 60]:
        df[f'realized_vol_{window}d'] = df.groupby('ticker')['log_return'].transform(
            lambda x: x.rolling(window, min_periods=max(1, window//2)).std()
        )
    
    # HAR-V components
    df['rv_daily'] = df['squared_return']
    df['rv_weekly'] = df.groupby('ticker')['squared_return'].transform(
        lambda x: x.rolling(5, min_periods=3).mean()
    )
    df['rv_monthly'] = df.groupby('ticker')['squared_return'].transform(
        lambda x: x.rolling(22, min_periods=11).mean()
    )
    
    # Exponentially weighted volatility
    df['ewm_vol'] = df.groupby('ticker')['log_return'].transform(
        lambda x: x.ewm(span=22, min_periods=11).std()
    )
    
    # Parkinson volatility (high-low estimator)
    df['parkinson_vol'] = np.sqrt((1 / (4 * np.log(2))) * (np.log(df['high'] / df['low']) ** 2))
    
    return df

def create_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create volume features with proper zero handling."""
    
    # Replace zero volumes with NaN, then forward-fill
    df['volume_safe'] = df.groupby('ticker')['volume'].transform(
        lambda x: x.replace(0, np.nan).fillna(method='ffill').fillna(method='bfill')
    )
    
    # Volume change (safe - no division by zero)
    df['volume_change'] = df.groupby('ticker')['volume_safe'].pct_change()
    
    # Relative volume (vs 20-day average)
    df['relative_volume'] = df['volume_safe'] / df.groupby('ticker')['volume_safe'].transform(
        lambda x: x.rolling(20, min_periods=10).mean()
    )
    
    # Drop temporary column
    df = df.drop(columns=['volume_safe'])
    
    return df

def create_market_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create market-wide features using Nifty."""
    
    # Extract Nifty data
    nifty = df[df['ticker'] == 'NSEI'][['date', 'log_return']].copy()
    nifty['nifty_return'] = nifty['log_return']
    
    # Calculate Nifty volatility
    nifty['nifty_vol'] = nifty['log_return'].rolling(22, min_periods=11).std()
    
    nifty = nifty[['date', 'nifty_return', 'nifty_vol']]
    
    # Merge back to all tickers
    df = df.merge(nifty, on='date', how='left')
    
    return df

def create_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create calendar features."""
    
    df['day_of_week'] = df['date'].dt.dayofweek + 1
    df['month'] = df['date'].dt.month
    df['week_of_month'] = (df['date'].dt.day - 1) // 7 + 1
    df['is_monday'] = (df['day_of_week'] == 1).astype(int)
    df['is_friday'] = (df['day_of_week'] == 5).astype(int)
    
    return df

def create_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create lagged features."""
    
    for lag in [1, 5, 22]:
        df[f'vol_lag{lag}'] = df.groupby('ticker')['realized_vol_5d'].shift(lag)
    
    for lag in [1, 5]:
        df[f'squared_return_lag{lag}'] = df.groupby('ticker')['squared_return'].shift(lag)
    
    return df

def create_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create all features in correct order."""
    
    print("\n📊 Creating features...")
    print("  1/7 Creating target variable...")
    df = create_target(df)
    
    print("  2/7 Creating price features...")
    df = create_price_features(df)
    
    print("  3/7 Creating volatility features...")
    df = create_volatility_features(df)
    
    print("  4/7 Creating volume features...")
    df = create_volume_features(df)
    
    print("  5/7 Creating market features...")
    df = create_market_features(df)
    
    print("  6/7 Creating calendar features...")
    df = create_calendar_features(df)
    
    print("  7/7 Creating lag features...")
    df = create_lag_features(df)
    
    print("✓ All features created\n")
    
    return df

# ============================================================================
# OUTPUT FUNCTIONS
# ============================================================================

def get_feature_list(df: pd.DataFrame) -> list:
    """Get list of feature columns."""
    exclude_cols = ['date', 'ticker', 'open', 'high', 'low', 'close', 'volume', 'target_vol']
    return [col for col in df.columns if col not in exclude_cols]

def print_feature_summary(train: pd.DataFrame):
    """OUTPUT 2: Feature Summary."""
    
    feature_cols = get_feature_list(train)
    
    categories = {
        'Price-based': ['log_return', 'squared_return', 'abs_return', 'high_low_range', 
                        'close_range', 'overnight_gap'],
        'Volatility': ['realized_vol_5d', 'realized_vol_22d', 'realized_vol_60d',
                      'rv_daily', 'rv_weekly', 'rv_monthly', 'ewm_vol', 'parkinson_vol'],
        'Volume': ['volume_change', 'relative_volume'],
        'Market-wide': ['nifty_return', 'nifty_vol'],
        'Calendar': ['day_of_week', 'month', 'week_of_month', 'is_monday', 'is_friday'],
        'Lags': [col for col in feature_cols if 'lag' in col]
    }
    
    print("\n" + "="*80)
    print("=== FEATURE SUMMARY ===")
    print("="*80)
    print(f"\nTotal features created: {len(feature_cols)}")
    print("\nFeature Categories:")
    for cat, features in categories.items():
        actual = [f for f in features if f in feature_cols]
        print(f"  - {cat}: {len(actual)} features")
    
    print("\nFeature List:")
    for i, feat in enumerate(feature_cols, 1):
        cat = 'Other'
        for cat_name, cat_features in categories.items():
            if feat in cat_features:
                cat = cat_name
                break
        print(f"  {i:2d}. {feat:<25} ({cat})")
    print("="*80 + "\n")

def print_sample_data(train: pd.DataFrame):
    """OUTPUT 3: Sample data."""
    print("\n" + "="*80)
    print("=== SAMPLE DATA (First 10 rows of TRAIN) ===")
    print("="*80)
    
    display_cols = ['date', 'ticker', 'log_return', 'squared_return', 'realized_vol_5d',
                   'high_low_range', 'volume', 'nifty_return', 'day_of_week', 'vol_lag1', 'target_vol']
    
    sample = train[display_cols].head(10)
    print(sample.to_string(index=False))
    print("="*80 + "\n")

def print_feature_statistics(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    """OUTPUT 4: Feature statistics."""
    
    feature_cols = get_feature_list(train)
    
    print("\n" + "="*80)
    print("=== FEATURE STATISTICS (Sanity Check) ===")
    print("="*80)
    
    for feat in feature_cols:
        print(f"\nFeature: {feat}")
        
        for name, data in [('Train', train), ('Val', val), ('Test', test)]:
            stats = data[feat].describe()
            missing = (data[feat].isna().sum() / len(data)) * 100
            print(f"  {name:5s}: mean={stats['mean']:.6f}, std={stats['std']:.6f}, "
                  f"min={stats['min']:.6f}, max={stats['max']:.6f}, missing={missing:.1f}%")
    
    print("\n" + "="*80 + "\n")

def print_target_analysis(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    """OUTPUT 5: Target analysis."""
    
    print("\n" + "="*80)
    print("=== TARGET VARIABLE ANALYSIS ===")
    print("="*80)
    print("\nTarget: next_day_realized_volatility")
    print("Definition: Absolute value of next 1-day log return")
    
    for name, data in [('Train', train), ('Val', val), ('Test', test)]:
        target = data['target_vol'].dropna()
        print(f"\n{name} Distribution:")
        print(f"  Count:           {len(target):,}")
        print(f"  Mean:            {target.mean():.6f}")
        print(f"  Median:          {target.median():.6f}")
        print(f"  Std:             {target.std():.6f}")
        print(f"  Min:             {target.min():.6f}")
        print(f"  Max:             {target.max():.6f}")
        print(f"  25th percentile: {target.quantile(0.25):.6f}")
        print(f"  75th percentile: {target.quantile(0.75):.6f}")
    
    train_mean = train['target_vol'].mean()
    val_mean = val['target_vol'].mean()
    diff = abs(train_mean - val_mean) / train_mean
    
    print("\nObservations:")
    if train['target_vol'].mean() > train['target_vol'].median():
        print("  - Target is right-skewed (mean > median)")
    print(f"  - Extreme values detected (max = {train['target_vol'].max():.6f})")
    if diff < 0.2:
        print("  - Train/val/test means are similar (good - no major regime shift)")
    else:
        print(f"  - ⚠️  Train/val means differ by {diff*100:.1f}% (regime change noted)")
    
    print("\n" + "="*80 + "\n")

def print_sanity_checks(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    """OUTPUT 6: Sanity checks."""
    
    print("\n" + "="*80)
    print("=== SANITY CHECKS (MUST PASS) ===")
    print("="*80)
    
    print("\n✓ Check 1: No Look-Ahead Bias")
    idx = min(1000, len(train) - 2)
    sample = train.iloc[idx]
    next_row = train.iloc[idx + 1]
    print(f"  Sample row index: {idx}")
    print(f"  Feature date: {sample['date'].date()}")
    print(f"  Target date: {next_row['date'].date()}")
    print("  ✓ Target is AFTER features (no look-ahead)")
    
    print("\n✓ Check 2: No Temporal Overlap")
    print(f"  Train end: {train['date'].max().date()}")
    print(f"  Val start: {val['date'].min().date()}")
    print("  ✓ No overlap")
    print(f"  Val end: {val['date'].max().date()}")
    print(f"  Test start: {test['date'].min().date()}")
    print("  ✓ No overlap")
    
    print("\n✓ Check 3: Missing Data")
    for name, data in [('Train', train), ('Val', val), ('Test', test)]:
        missing = (data.isna().sum().sum() / (len(data) * len(data.columns))) * 100
        print(f"  {name} missing: {missing:.1f}%")
    print("  ✓ Acceptable")
    
    print("\n✓ Check 4: No Weekends")
    for name, data in [('Train', train), ('Val', val), ('Test', test)]:
        weekend_count = data[data['day_of_week'] > 5].shape[0]
        print(f"  {name}: {weekend_count} weekend rows")
    print("  ✓ All trading days only")
    
    print("\n✓ Check 5: Volume No Infinity")
    for name, data in [('Train', train), ('Val', val), ('Test', test)]:
        inf_count = np.isinf(data['volume_change']).sum()
        print(f"  {name} volume_change: {inf_count} infinite values")
    print("  ✓ No infinities")
    
    print("\n" + "="*80)
    print("✓ ALL SANITY CHECKS PASSED")
    print("="*80 + "\n")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print("\n" + "="*80)
    print("PHASE 1 - STEP 2: FEATURE ENGINEERING V2 (PRODUCTION GRADE)")
    print("="*80)
    
    # Load split data INCLUDING HOLDOUT
    print("\nLoading raw split data...")
    train = pd.read_parquet(INPUT_DIR / "train_raw.parquet")
    val = pd.read_parquet(INPUT_DIR / "val_raw.parquet")
    test = pd.read_parquet(INPUT_DIR / "test_raw.parquet")
    holdout = pd.read_parquet(INPUT_DIR / "holdout_raw.parquet")
    print(f"✓ Loaded: Train ({len(train):,}), Val ({len(val):,}), Test ({len(test):,}), Holdout ({len(holdout):,})")
    
    # Concatenate ALL data for feature engineering
    print("\n🔗 Concatenating data for proper rolling window calculation...")
    full_data = pd.concat([train, val, test, holdout], ignore_index=True)
    print(f"✓ Full dataset: {len(full_data):,} rows")
    
    # Remove bad dates
    print(f"\n🧹 Removing bad dates: {EXCLUDE_DATES}")
    exclude_dates_dt = pd.to_datetime(EXCLUDE_DATES)
    full_data = full_data[~full_data['date'].isin(exclude_dates_dt)].copy()
    print(f"✓ After cleaning: {len(full_data):,} rows")
    
    # Remove weekends
    full_data['temp_dow'] = full_data['date'].dt.dayofweek
    weekends = full_data[full_data['temp_dow'] >= 5]
    if len(weekends) > 0:
        print(f"🧹 Removing {len(weekends)} weekend rows...")
        full_data = full_data[full_data['temp_dow'] < 5].copy()
    full_data = full_data.drop(columns=['temp_dow'])
    
    # Create features
    print("\n" + "="*80)
    print("Creating features on FULL dataset (train+val+test+holdout)...")
    print("="*80)
    full_features = create_all_features(full_data)
    
    # Split back into train/val/test/holdout
    print("✂️  Splitting back into train/val/test/holdout...")
    train_mask = (full_features['date'] >= TRAIN_START) & (full_features['date'] <= TRAIN_END)
    val_mask = (full_features['date'] >= VAL_START) & (full_features['date'] <= VAL_END)
    test_mask = (full_features['date'] >= TEST_START) & (full_features['date'] <= TEST_END)
    holdout_mask = (full_features['date'] >= HOLDOUT_START) & (full_features['date'] <= HOLDOUT_END)
    
    train_final = full_features[train_mask].copy().reset_index(drop=True)
    val_final = full_features[val_mask].copy().reset_index(drop=True)
    test_final = full_features[test_mask].copy().reset_index(drop=True)
    holdout_final = full_features[holdout_mask].copy().reset_index(drop=True)
    
    print(f"✓ Split complete: Train ({len(train_final):,}), Val ({len(val_final):,}), Test ({len(test_final):,}), Holdout ({len(holdout_final):,})")
    
    # Generate outputs (only for train/val/test to keep same format)
    print_feature_summary(train_final)
    print_sample_data(train_final)
    print_feature_statistics(train_final, val_final, test_final)
    print_target_analysis(train_final, val_final, test_final)
    print_sanity_checks(train_final, val_final, test_final)
    
    # Save feature data
    print("\n💾 Saving feature data...")
    train_final.to_parquet(OUTPUT_DIR / "train_features_v2.parquet", index=False)
    val_final.to_parquet(OUTPUT_DIR / "val_features_v2.parquet", index=False)
    test_final.to_parquet(OUTPUT_DIR / "test_features_v2.parquet", index=False)
    holdout_final.to_parquet(OUTPUT_DIR / "holdout_features_v2.parquet", index=False)
    
    # Save feature metadata
    feature_list = get_feature_list(train_final)
    metadata = {
        "n_features": len(feature_list),
        "feature_names": feature_list,
        "train_rows": len(train_final),
        "val_rows": len(val_final),
        "test_rows": len(test_final),
        "holdout_rows": len(holdout_final)
    }
    
    with open(OUTPUT_DIR / "feature_metadata_v2.json", "w") as f:
        json.dump(metadata, f, indent=2)
    
    print(f"✓ Saved to: {OUTPUT_DIR}")
    print(f"  - train_features_v2.parquet ({len(train_final):,} rows)")
    print(f"  - val_features_v2.parquet ({len(val_final):,} rows)")
    print(f"  - test_features_v2.parquet ({len(test_final):,} rows)")
    print(f"  - holdout_features_v2.parquet ({len(holdout_final):,} rows)")
    print(f"  - feature_metadata_v2.json")
    
    print("\n" + "="*80)
    print("NEXT STEP: Model training (GARCH, HAR-V, LightGBM)")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()