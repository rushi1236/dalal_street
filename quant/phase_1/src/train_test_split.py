"""
Phase 1 - Step 1: Train/Validation/Test/Holdout Split for Indian Equity Markets
================================================================================
This script loads raw OHLCV data and splits it chronologically.

Split Strategy:
- Train:      2015-01-01 to 2022-12-31
- Validation: 2023-01-01 to 2023-12-31  
- Test:       2024-01-01 to 2024-12-31
- Holdout:    2025-01-01 to 2025-10-17

NO FEATURE ENGINEERING YET - just load and split.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import json

# ============================================================================
# CONFIGURATION
# ============================================================================

# Paths
BASE_DIR = Path.home() / "Documents" / "ML" / "street"
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "phase1_outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Assets to load
ASSETS = [
    "NSEI",           # Nifty 50 Index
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
    "WIPRO.NS"
]

# Split dates
TRAIN_START = "2015-01-01"
TRAIN_END = "2022-12-31"
VAL_START = "2023-01-01"
VAL_END = "2023-12-31"
TEST_START = "2024-01-01"
TEST_END = "2024-12-31"
HOLDOUT_START = "2025-01-01"
HOLDOUT_END = "2025-10-17"

# ============================================================================
# FUNCTIONS
# ============================================================================

def load_raw_data(ticker: str) -> pd.DataFrame:
    """Load raw OHLCV data for a single ticker."""
    file_path = RAW_DATA_DIR / f"{ticker}.csv"
    
    if not file_path.exists():
        print(f"⚠️  WARNING: {ticker}.csv not found, skipping...")
        return None
    
    df = pd.read_csv(file_path)
    
    # Standardize column names (Yahoo Finance format)
    df.columns = df.columns.str.lower().str.replace(' ', '_')
    
    # Parse date
    df['date'] = pd.to_datetime(df['date'])
    
    # Add ticker column
    df['ticker'] = ticker
    
    # Keep only what we need
    df = df[['date', 'ticker', 'open', 'high', 'low', 'close', 'volume']]
    
    # Sort by date
    df = df.sort_values('date').reset_index(drop=True)
    
    return df

def split_data(df: pd.DataFrame):
    """
    Split data chronologically into train/val/test/holdout.
    
    Returns:
        (train_df, val_df, test_df, holdout_df)
    """
    # Dates to exclude (NSEI missing data or Muhurat trading)
    EXCLUDE_DATES = [
        '2016-01-01', '2016-08-12', '2018-01-01', 
        '2019-01-01', '2019-10-27', '2020-11-14'
    ]
    exclude_dates = pd.to_datetime(EXCLUDE_DATES)
    
    # Remove excluded dates from all assets
    df = df[~df['date'].isin(exclude_dates)].copy()
    
    # Now split chronologically
    train_mask = (df['date'] >= TRAIN_START) & (df['date'] <= TRAIN_END)
    val_mask = (df['date'] >= VAL_START) & (df['date'] <= VAL_END)
    test_mask = (df['date'] >= TEST_START) & (df['date'] <= TEST_END)
    holdout_mask = (df['date'] >= HOLDOUT_START) & (df['date'] <= HOLDOUT_END)
    
    train = df[train_mask].copy()
    val = df[val_mask].copy()
    test = df[test_mask].copy()
    holdout = df[holdout_mask].copy()
    
    return train, val, test, holdout

def print_split_summary(train, val, test, holdout):
    """Print OUTPUT 1 exactly as specified."""
    
    print("\n" + "="*80)
    print("=== INDIAN EQUITY MARKETS ===")
    print("="*80)
    
    # Overall date range
    all_data = pd.concat([train, val, test, holdout])
    min_date = all_data['date'].min().strftime('%Y-%m-%d')
    max_date = all_data['date'].max().strftime('%Y-%m-%d')
    print(f"\nData Range: {min_date} to {max_date}")
    
    # Assets
    print(f"\nAssets ({len(ASSETS)} total):")
    for asset in ASSETS:
        print(f"  - {asset}")
    
    # Split summary
    print("\nSplit:")
    print(f"  Train:      {TRAIN_START} to {TRAIN_END}  (N={len(train['date'].unique())} trading days)")
    print(f"  Validation: {VAL_START} to {VAL_END}  (N={len(val['date'].unique())} trading days)")
    print(f"  Test:       {TEST_START} to {TEST_END}  (N={len(test['date'].unique())} trading days)")
    print(f"  Holdout:    {HOLDOUT_START} to {HOLDOUT_END}  (N={len(holdout['date'].unique())} trading days)")
    
    # Row counts
    print("\nTotal Rows:")
    print(f"  Train:   {len(train):,} rows ({len(train['date'].unique())} days × {len(train['ticker'].unique())} assets)")
    print(f"  Val:     {len(val):,} rows ({len(val['date'].unique())} days × {len(val['ticker'].unique())} assets)")
    print(f"  Test:    {len(test):,} rows ({len(test['date'].unique())} days × {len(test['ticker'].unique())} assets)")
    print(f"  Holdout: {len(holdout):,} rows ({len(holdout['date'].unique())} days × {len(holdout['ticker'].unique())} assets)")
    
    # Per-asset breakdown
    print("\nPer-Asset Row Counts:")
    print(f"{'Ticker':<20} {'Train':>10} {'Val':>10} {'Test':>10} {'Holdout':>10}")
    print("-" * 65)
    for ticker in sorted(train['ticker'].unique()):
        train_count = len(train[train['ticker'] == ticker])
        val_count = len(val[val['ticker'] == ticker])
        test_count = len(test[test['ticker'] == ticker])
        holdout_count = len(holdout[holdout['ticker'] == ticker])
        print(f"{ticker:<20} {train_count:>10,} {val_count:>10,} {test_count:>10,} {holdout_count:>10,}")
    
    print("\n" + "="*80)
    print("✓ Data split complete. NO FEATURES CREATED YET.")
    print("="*80 + "\n")

def save_split_data(train, val, test, holdout):
    """Save split data to disk."""
    train.to_parquet(OUTPUT_DIR / "train_raw.parquet", index=False)
    val.to_parquet(OUTPUT_DIR / "val_raw.parquet", index=False)
    test.to_parquet(OUTPUT_DIR / "test_raw.parquet", index=False)
    holdout.to_parquet(OUTPUT_DIR / "holdout_raw.parquet", index=False)
    
    # Save split metadata
    metadata = {
        "train_start": TRAIN_START,
        "train_end": TRAIN_END,
        "val_start": VAL_START,
        "val_end": VAL_END,
        "test_start": TEST_START,
        "test_end": TEST_END,
        "holdout_start": HOLDOUT_START,
        "holdout_end": HOLDOUT_END,
        "train_rows": len(train),
        "val_rows": len(val),
        "test_rows": len(test),
        "holdout_rows": len(holdout),
        "assets": ASSETS,
        "created_at": datetime.now().isoformat()
    }
    
    with open(OUTPUT_DIR / "split_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    
    print(f"✓ Data saved to: {OUTPUT_DIR}")
    print(f"  - train_raw.parquet ({len(train):,} rows)")
    print(f"  - val_raw.parquet ({len(val):,} rows)")
    print(f"  - test_raw.parquet ({len(test):,} rows)")
    print(f"  - holdout_raw.parquet ({len(holdout):,} rows)")
    print(f"  - split_metadata.json")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print("\n" + "="*80)
    print("PHASE 1 - STEP 1: DATA LOADING & SPLITTING")
    print("="*80)
    
    # Load all assets
    print("\nLoading raw data...")
    all_data = []
    
    for ticker in ASSETS:
        print(f"  Loading {ticker}...", end=" ")
        df = load_raw_data(ticker)
        if df is not None:
            all_data.append(df)
            print(f"✓ ({len(df):,} rows)")
        else:
            print("✗ (not found)")
    
    # Combine all data
    combined = pd.concat(all_data, ignore_index=True)
    print(f"\n✓ Loaded {len(combined):,} total rows")
    
    # Split data
    print("\nSplitting data chronologically...")
    train, val, test, holdout = split_data(combined)
    
    # Print summary (OUTPUT 1)
    print_split_summary(train, val, test, holdout)
    
    # Save to disk
    print("\nSaving split data...")
    save_split_data(train, val, test, holdout)
    
    print("\n" + "="*80)
    print("NEXT STEP: Feature engineering on TRAIN set only")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()