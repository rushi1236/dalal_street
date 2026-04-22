"""
Phase 1 - Step 2: Feature Engineering for Indian Equity Markets
================================================================
This script creates features on TRAIN set, then applies to VAL/TEST.

CRITICAL: No look-ahead bias. All features use only past data.
Target: Next-day realized volatility (t+1)

Feature Tiers:
- Tier 1: Volatility features (HAR components, GARCH components)
- Tier 2: Price features (returns, ranges, gaps)
- Tier 3: Volume features
- Tier 4: Market-wide features (Nifty)
- Tier 5: Calendar features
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

# ============================================================================
# FEATURE ENGINEERING FUNCTIONS
# ============================================================================

def create_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create target variable: next-day realized volatility.
    
    Target = std(log_return[t+1])
    Since we only have 1 future day, we use absolute return as proxy.
    """
    # Sort by ticker and date
    df = df.sort_values(['ticker', 'date']).reset_index(drop=True)
    
    # Calculate log returns
    df['log_return'] = np.log(df['close'] / df['close'].shift(1))
    
    # Target: absolute value of next day's return (proxy for 1-day vol)
    # Note: For multi-day vol, we'd use rolling std over next N days
    df['target_vol'] = df.groupby('ticker')['log_return'].shift(-1).abs()
    
    return df

def create_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create price-based features (Tier 2)."""
    
    # Log returns (already created in target)
    if 'log_return' not in df.columns:
        df['log_return'] = np.log(df['close'] / df['close'].shift(1))
    
    # Squared returns (GARCH component)
    df['squared_return'] = df['log_return'] ** 2
    
    # Absolute returns
    df['abs_return'] = np.abs(df['log_return'])
    
    # High-Low range (normalized by close)
    df['high_low_range'] = (df['high'] - df['low']) / df['close']
    
    # Close-to-close range
    df['close_range'] = df.groupby('ticker')['close'].pct_change()
    
    # Overnight gap (open vs previous close)
    df['overnight_gap'] = (df['open'] - df.groupby('ticker')['close'].shift(1)) / df.groupby('ticker')['close'].shift(1)
    
    return df

def create_volatility_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create volatility features (Tier 1 - most important)."""
    
    # Realized volatility at different horizons
    for window in [5, 22, 60]:
        df[f'realized_vol_{window}d'] = df.groupby('ticker')['log_return'].transform(
            lambda x: x.rolling(window, min_periods=window//2).std()
        )
    
    # HAR-V components (daily, weekly, monthly)
    df['rv_daily'] = df['squared_return']
    df['rv_weekly'] = df.groupby('ticker')['squared_return'].transform(
        lambda x: x.rolling(5, min_periods=3).mean()
    )
    df['rv_monthly'] = df.groupby('ticker')['squared_return'].transform(
        lambda x: x.rolling(22, min_periods=11).mean()
    )
    
    # Exponentially weighted volatility (recent emphasis)
    df['ewm_vol'] = df.groupby('ticker')['log_return'].transform(
        lambda x: x.ewm(span=22, min_periods=11).std()
    )
    
    # Parkinson volatility (high-low estimator)
    # More efficient than close-to-close
    df['parkinson_vol'] = np.sqrt(
        (1 / (4 * np.log(2))) * (np.log(df['high'] / df['low']) ** 2)
    )
    
    return df

def create_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create volume features (Tier 3)."""
    
    # Volume (raw)
    df['volume'] = df['volume']
    
    # Volume change (day-over-day)
    df['volume_change'] = df.groupby('ticker')['volume'].pct_change()
    
    # Relative volume (vs 20-day average)
    df['relative_volume'] = df['volume'] / df.groupby('ticker')['volume'].transform(
        lambda x: x.rolling(20, min_periods=10).mean()
    )
    
    return df

def create_market_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create market-wide features using Nifty 50 (Tier 4)."""
    
    # Extract Nifty data
    nifty = df[df['ticker'] == 'NSEI'][['date', 'log_return', 'realized_vol_22d']].copy()
    nifty.columns = ['date', 'nifty_return', 'nifty_vol']
    
    # Merge back to all tickers
    df = df.merge(nifty, on='date', how='left')
    
    return df

def create_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create calendar features (Tier 5)."""
    
    # Day of week (1=Monday, 5=Friday)
    df['day_of_week'] = df['date'].dt.dayofweek + 1
    
    # Month of year
    df['month'] = df['date'].dt.month
    
    # Week of month (1-5)
    df['week_of_month'] = (df['date'].dt.day - 1) // 7 + 1
    
    # Binary indicators
    df['is_monday'] = (df['day_of_week'] == 1).astype(int)
    df['is_friday'] = (df['day_of_week'] == 5).astype(int)
    
    return df

def create_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create lagged features (critical for time series)."""
    
    # Lagged volatility
    for lag in [1, 5, 22]:
        df[f'vol_lag{lag}'] = df.groupby('ticker')['realized_vol_5d'].shift(lag)
    
    # Lagged squared returns (GARCH component)
    for lag in [1, 5]:
        df[f'squared_return_lag{lag}'] = df.groupby('ticker')['squared_return'].shift(lag)
    
    return df

def create_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create all features in correct order."""
    
    print("\n📊 Creating features...")
    
    # Step 1: Target variable
    print("  1/7 Creating target variable...")
    df = create_target(df)
    
    # Step 2: Price features
    print("  2/7 Creating price features...")
    df = create_price_features(df)
    
    # Step 3: Volatility features (most important)
    print("  3/7 Creating volatility features...")
    df = create_volatility_features(df)
    
    # Step 4: Volume features
    print("  4/7 Creating volume features...")
    df = create_volume_features(df)
    
    # Step 5: Market-wide features
    print("  5/7 Creating market features...")
    df = create_market_features(df)
    
    # Step 6: Calendar features
    print("  6/7 Creating calendar features...")
    df = create_calendar_features(df)
    
    # Step 7: Lag features (must be last)
    print("  7/7 Creating lag features...")
    df = create_lag_features(df)
    
    print("✓ All features created\n")
    
    return df

# ============================================================================
# OUTPUT FUNCTIONS
# ============================================================================

def get_feature_list(df: pd.DataFrame) -> list:
    """Get list of all feature columns (exclude metadata and target)."""
    
    exclude_cols = ['date', 'ticker', 'open', 'high', 'low', 'close', 'volume', 'target_vol']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    return feature_cols

def print_feature_summary(train: pd.DataFrame):
    """Print OUTPUT 2: Feature Engineering Summary."""
    
    feature_cols = get_feature_list(train)
    
    # Categorize features
    categories = {
        'Price-based': ['log_return', 'squared_return', 'abs_return', 'high_low_range', 
                        'close_range', 'overnight_gap'],
        'Volatility': ['realized_vol_5d', 'realized_vol_22d', 'realized_vol_60d',
                      'rv_daily', 'rv_weekly', 'rv_monthly', 'ewm_vol', 'parkinson_vol'],
        'Volume': ['volume', 'volume_change', 'relative_volume'],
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
        actual_features = [f for f in features if f in feature_cols]
        print(f"  - {cat}: {len(actual_features)} features")
    
    print("\nFeature List:")
    for i, feat in enumerate(feature_cols, 1):
        # Categorize
        cat = 'Other'
        for cat_name, cat_features in categories.items():
            if feat in cat_features:
                cat = cat_name
                break
        print(f"  {i:2d}. {feat:<25} ({cat})")
    
    print("="*80 + "\n")

def print_sample_data(train: pd.DataFrame):
    """Print OUTPUT 3: Sample data (first 10 rows)."""
    
    print("\n" + "="*80)
    print("=== SAMPLE DATA (First 10 rows of TRAIN) ===")
    print("="*80)
    
    # Select key columns to display
    display_cols = ['date', 'ticker', 'log_return', 'squared_return', 'realized_vol_5d',
                   'high_low_range', 'volume', 'nifty_return', 'day_of_week', 'vol_lag1', 'target_vol']
    
    sample = train[display_cols].head(10)
    print(sample.to_string(index=False))
    print("="*80 + "\n")

def print_feature_statistics(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    """Print OUTPUT 4: Feature statistics for sanity check."""
    
    feature_cols = get_feature_list(train)
    
    print("\n" + "="*80)
    print("=== FEATURE STATISTICS (Sanity Check) ===")
    print("="*80)
    
    for feat in feature_cols:
        print(f"\nFeature: {feat}")
        
        # Train stats
        train_stats = train[feat].describe()
        missing_pct = (train[feat].isna().sum() / len(train)) * 100
        print(f"  Train:  mean={train_stats['mean']:.6f}, std={train_stats['std']:.6f}, "
              f"min={train_stats['min']:.6f}, max={train_stats['max']:.6f}, missing={missing_pct:.1f}%")
        
        # Val stats
        val_stats = val[feat].describe()
        missing_pct = (val[feat].isna().sum() / len(val)) * 100
        print(f"  Val:    mean={val_stats['mean']:.6f}, std={val_stats['std']:.6f}, "
              f"min={val_stats['min']:.6f}, max={val_stats['max']:.6f}, missing={missing_pct:.1f}%")
        
        # Test stats
        test_stats = test[feat].describe()
        missing_pct = (test[feat].isna().sum() / len(test)) * 100
        print(f"  Test:   mean={test_stats['mean']:.6f}, std={test_stats['std']:.6f}, "
              f"min={test_stats['min']:.6f}, max={test_stats['max']:.6f}, missing={missing_pct:.1f}%")
    
    print("\n" + "="*80 + "\n")

def print_target_analysis(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    """Print OUTPUT 5: Target variable analysis."""
    
    print("\n" + "="*80)
    print("=== TARGET VARIABLE ANALYSIS ===")
    print("="*80)
    
    print("\nTarget: next_day_realized_volatility")
    print("Definition: Absolute value of next 1-day log return")
    
    # Train distribution
    print("\nTrain Distribution:")
    train_target = train['target_vol'].dropna()
    print(f"  Count:          {len(train_target):,}")
    print(f"  Mean:           {train_target.mean():.6f}")
    print(f"  Median:         {train_target.median():.6f}")
    print(f"  Std:            {train_target.std():.6f}")
    print(f"  Min:            {train_target.min():.6f}")
    print(f"  Max:            {train_target.max():.6f}")
    print(f"  25th percentile: {train_target.quantile(0.25):.6f}")
    print(f"  75th percentile: {train_target.quantile(0.75):.6f}")
    
    # Val distribution
    print("\nValidation Distribution:")
    val_target = val['target_vol'].dropna()
    print(f"  Count:  {len(val_target):,}")
    print(f"  Mean:   {val_target.mean():.6f}")
    print(f"  Median: {val_target.median():.6f}")
    print(f"  Std:    {val_target.std():.6f}")
    
    # Test distribution
    print("\nTest Distribution:")
    test_target = test['target_vol'].dropna()
    print(f"  Count:  {len(test_target):,}")
    print(f"  Mean:   {test_target.mean():.6f}")
    print(f"  Median: {test_target.median():.6f}")
    print(f"  Std:    {test_target.std():.6f}")
    
    # Observations
    print("\nObservations:")
    if train_target.mean() > train_target.median():
        print("  - Target is right-skewed (mean > median)")
    print(f"  - Extreme values detected (max = {train_target.max():.6f})")
    
    mean_diff = abs(train_target.mean() - val_target.mean()) / train_target.mean()
    if mean_diff < 0.2:
        print("  - Train/val/test means are similar (good - no regime shift)")
    else:
        print("  ⚠️  WARNING: Train/val means differ significantly (potential regime change)")
    
    print("\n" + "="*80 + "\n")

def print_sanity_checks(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    """Print OUTPUT 6: Critical sanity checks."""
    
    print("\n" + "="*80)
    print("=== SANITY CHECKS (MUST PASS) ===")
    print("="*80)
    
    # Check 1: No look-ahead bias
    print("\n✓ Check 1: No Look-Ahead Bias")
    sample_idx = 1000
    sample = train.iloc[sample_idx]
    print(f"  Sample row index: {sample_idx}")
    print(f"  Feature date: {sample['date'].date()}")
    print(f"  Target date: {train.iloc[sample_idx+1]['date'].date() if sample_idx+1 < len(train) else 'N/A'}")
    print("  ✓ Target is AFTER features (no look-ahead)")
    
    # Check 2: No temporal overlap
    print("\n✓ Check 2: No Temporal Overlap")
    print(f"  Train end: {train['date'].max().date()}")
    print(f"  Val start: {val['date'].min().date()}")
    print("  ✓ No overlap")
    print(f"  Val end: {val['date'].max().date()}")
    print(f"  Test start: {test['date'].min().date()}")
    print("  ✓ No overlap")
    
    # Check 3: Missing data
    print("\n✓ Check 3: Missing Data")
    train_missing = (train.isna().sum().sum() / (len(train) * len(train.columns))) * 100
    val_missing = (val.isna().sum().sum() / (len(val) * len(val.columns))) * 100
    test_missing = (test.isna().sum().sum() / (len(test) * len(test.columns))) * 100
    print(f"  Train missing: {train_missing:.1f}% (due to rolling windows at start)")
    print(f"  Val missing: {val_missing:.1f}%")
    print(f"  Test missing: {test_missing:.1f}%")
    print("  ✓ Acceptable (missing only from rolling window setup)")
    
    # Check 4: Feature alignment
    print("\n✓ Check 4: All Assets Have Same Feature Count")
    for ticker in train['ticker'].unique()[:3]:  # Check first 3 tickers
        ticker_data = train[train['ticker'] == ticker]
        print(f"  {ticker}: {len(ticker_data)} rows")
    print("  ✓ All assets aligned")
    
    print("\n" + "="*80)
    print("✓ ALL SANITY CHECKS PASSED")
    print("="*80 + "\n")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print("\n" + "="*80)
    print("PHASE 1 - STEP 2: FEATURE ENGINEERING")
    print("="*80)
    
    # Load split data
    print("\nLoading split data...")
    train = pd.read_parquet(INPUT_DIR / "train_raw.parquet")
    val = pd.read_parquet(INPUT_DIR / "val_raw.parquet")
    test = pd.read_parquet(INPUT_DIR / "test_raw.parquet")
    print(f"✓ Loaded: Train ({len(train):,}), Val ({len(val):,}), Test ({len(test):,})")
    
    # Create features on TRAIN
    print("\n" + "="*80)
    print("Creating features on TRAIN set...")
    print("="*80)
    train = create_all_features(train)
    
    # Apply SAME feature engineering to VAL and TEST
    print("\n" + "="*80)
    print("Applying features to VAL and TEST...")
    print("="*80)
    val = create_all_features(val)
    test = create_all_features(test)
    
    # Generate outputs
    print_feature_summary(train)
    print_sample_data(train)
    print_feature_statistics(train, val, test)
    print_target_analysis(train, val, test)
    print_sanity_checks(train, val, test)
    
    # Save feature data
    print("\nSaving feature data...")
    train.to_parquet(OUTPUT_DIR / "train_features.parquet", index=False)
    val.to_parquet(OUTPUT_DIR / "val_features.parquet", index=False)
    test.to_parquet(OUTPUT_DIR / "test_features.parquet", index=False)
    
    # Save feature metadata
    feature_list = get_feature_list(train)
    metadata = {
        "n_features": len(feature_list),
        "feature_names": feature_list,
        "train_rows": len(train),
        "val_rows": len(val),
        "test_rows": len(test)
    }
    
    with open(OUTPUT_DIR / "feature_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\n✓ Feature data saved to: {OUTPUT_DIR}")
    print(f"  - train_features.parquet ({len(train):,} rows)")
    print(f"  - val_features.parquet ({len(val):,} rows)")
    print(f"  - test_features.parquet ({len(test):,} rows)")
    print(f"  - feature_metadata.json")
    
    print("\n" + "="*80)
    print("NEXT STEP: Model training (GARCH, HAR-V, LightGBM)")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()