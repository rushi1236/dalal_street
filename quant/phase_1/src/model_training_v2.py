"""
Phase 1 - Step 3: Model Training (Option A - Simple Backtesting)
=================================================================
Trains 3 volatility models:
1. GARCH(1,1) - Classic econometric approach
2. HAR-V - Heterogeneous Autoregressive Volatility
3. LightGBM - Machine learning approach

Evaluation metrics:
- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)
- QLIKE (Quasi-Likelihood loss - standard in vol forecasting)
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
import time
import warnings
warnings.filterwarnings('ignore')

# Models
from arch import arch_model  # GARCH
from sklearn.linear_model import LinearRegression  # HAR-V
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_DIR = Path.home() / "Documents" / "ML" / "street"
INPUT_DIR = BASE_DIR / "phase1_outputs"
OUTPUT_DIR = BASE_DIR / "phase1_outputs" / "models"
OUTPUT_DIR.mkdir(exist_ok=True)

# ============================================================================
# EVALUATION METRICS
# ============================================================================

def qlike_loss(y_true, y_pred):
    """
    QLIKE (Quasi-Likelihood) loss function.
    Standard metric for volatility forecasting.
    Lower is better.
    
    QLIKE = (y_true / y_pred) - log(y_true / y_pred) - 1
    """
    # Avoid division by zero - use realistic minimum volatility (0.1% daily)
    y_pred = np.maximum(y_pred, 0.001)
    y_true = np.maximum(y_true, 0.001)
    
    ratio = y_true / y_pred
    return np.mean(ratio - np.log(ratio) - 1)

def evaluate_model(y_true, y_pred, model_name):
    """Calculate all evaluation metrics."""
    
    # Remove NaN values
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    qlike = qlike_loss(y_true, y_pred)
    
    return {
        'model': model_name,
        'rmse': rmse,
        'mae': mae,
        'qlike': qlike
    }

# ============================================================================
# MODEL 1: GARCH(1,1)
# ============================================================================

def train_garch(train_df, val_df, test_df):
    """
    Train GARCH(1,1) model for each ticker separately.
    GARCH uses only the returns series (no external features).
    """
    
    print("\n" + "="*80)
    print("MODEL 1: GARCH(1,1)")
    print("="*80)
    
    start_time = time.time()
    
    # Storage for predictions
    train_preds = []
    val_preds = []
    test_preds = []
    
    tickers = train_df['ticker'].unique()
    
    for ticker in tickers:
        print(f"  Training GARCH for {ticker}...", end=" ")
        
        # Get ticker data
        train_ticker = train_df[train_df['ticker'] == ticker].copy()
        val_ticker = val_df[val_df['ticker'] == ticker].copy()
        test_ticker = test_df[test_df['ticker'] == ticker].copy()
        
        # GARCH uses returns (scaled by 100 for numerical stability)
        train_returns = train_ticker['log_return'].dropna() * 100
        
        try:
            # Fit GARCH(1,1)
            model = arch_model(train_returns, vol='Garch', p=1, q=1, rescale=False)
            res = model.fit(disp='off', show_warning=False)
            
            # Forecast volatility
            # For train: use fitted values
            train_vol = res.conditional_volatility / 100  # Scale back
            
            # For val/test: forecast one-step ahead iteratively
            # Note: This is simplified - in production you'd do proper rolling forecast
            val_vol = np.full(len(val_ticker), train_vol.iloc[-1])  # Naive: use last train vol
            test_vol = np.full(len(test_ticker), train_vol.iloc[-1])
            
            # Store predictions
            train_ticker_pred = train_ticker.copy()
            train_ticker_pred['garch_pred'] = np.nan
            train_ticker_pred.loc[train_ticker_pred['log_return'].notna(), 'garch_pred'] = train_vol.values
            
            val_ticker['garch_pred'] = val_vol
            test_ticker['garch_pred'] = test_vol
            
            train_preds.append(train_ticker_pred[['date', 'ticker', 'target_vol', 'garch_pred']])
            val_preds.append(val_ticker[['date', 'ticker', 'target_vol', 'garch_pred']])
            test_preds.append(test_ticker[['date', 'ticker', 'target_vol', 'garch_pred']])
            
            print("✓")
            
        except Exception as e:
            print(f"✗ (Error: {str(e)[:50]})")
            # Use mean as fallback
            train_ticker['garch_pred'] = train_ticker['target_vol'].mean()
            val_ticker['garch_pred'] = train_ticker['target_vol'].mean()
            test_ticker['garch_pred'] = train_ticker['target_vol'].mean()
            
            train_preds.append(train_ticker[['date', 'ticker', 'target_vol', 'garch_pred']])
            val_preds.append(val_ticker[['date', 'ticker', 'target_vol', 'garch_pred']])
            test_preds.append(test_ticker[['date', 'ticker', 'target_vol', 'garch_pred']])
    
    # Combine predictions
    train_results = pd.concat(train_preds, ignore_index=True)
    val_results = pd.concat(val_preds, ignore_index=True)
    test_results = pd.concat(test_preds, ignore_index=True)
    
    # Evaluate
    train_metrics = evaluate_model(train_results['target_vol'].values, 
                                   train_results['garch_pred'].values, 'GARCH')
    val_metrics = evaluate_model(val_results['target_vol'].values, 
                                 val_results['garch_pred'].values, 'GARCH')
    test_metrics = evaluate_model(test_results['target_vol'].values, 
                                  test_results['garch_pred'].values, 'GARCH')
    
    training_time = time.time() - start_time
    
    # Print results
    print("\nTrain Performance:")
    print(f"  RMSE:  {train_metrics['rmse']:.6f}")
    print(f"  MAE:   {train_metrics['mae']:.6f}")
    print(f"  QLIKE: {train_metrics['qlike']:.6f}")
    
    print("\nValidation Performance:")
    print(f"  RMSE:  {val_metrics['rmse']:.6f}")
    print(f"  MAE:   {val_metrics['mae']:.6f}")
    print(f"  QLIKE: {val_metrics['qlike']:.6f}")
    
    print("\nTest Performance:")
    print(f"  RMSE:  {test_metrics['rmse']:.6f}")
    print(f"  MAE:   {test_metrics['mae']:.6f}")
    print(f"  QLIKE: {test_metrics['qlike']:.6f}")
    
    print(f"\nTraining time: {training_time:.1f} seconds")
    print("Notes: Per-ticker GARCH models. Val/test use last train volatility (simplified).")
    
    return train_metrics, val_metrics, test_metrics, train_results, val_results, test_results

# ============================================================================
# MODEL 2: HAR-V
# ============================================================================

def train_harv(train_df, val_df, test_df):
    """
    Train HAR-V (Heterogeneous Autoregressive Volatility) model.
    Uses rv_daily, rv_weekly, rv_monthly as features.
    """
    
    print("\n" + "="*80)
    print("MODEL 2: HAR-V")
    print("="*80)
    
    start_time = time.time()
    
    # HAR-V features
    har_features = ['rv_daily', 'rv_weekly', 'rv_monthly']
    
    # Prepare data
    X_train = train_df[har_features].dropna()
    y_train = train_df.loc[X_train.index, 'target_vol']
    
    X_val = val_df[har_features].dropna()
    y_val = val_df.loc[X_val.index, 'target_vol']
    
    X_test = test_df[har_features].dropna()
    y_test = test_df.loc[X_test.index, 'target_vol']
    
    # Remove rows where target is NaN
    train_mask = ~y_train.isna()
    X_train = X_train[train_mask]
    y_train = y_train[train_mask]
    
    val_mask = ~y_val.isna()
    X_val = X_val[val_mask]
    y_val = y_val[val_mask]
    
    test_mask = ~y_test.isna()
    X_test = X_test[test_mask]
    y_test = y_test[test_mask]
    
    print(f"  Training on {len(X_train):,} samples...")
    
    # Train HAR-V (simple linear regression)
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Predictions
    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)
    
    # Clip predictions to be non-negative
    train_pred = np.maximum(train_pred, 0)
    val_pred = np.maximum(val_pred, 0)
    test_pred = np.maximum(test_pred, 0)
    
    # Evaluate
    train_metrics = evaluate_model(y_train.values, train_pred, 'HAR-V')
    val_metrics = evaluate_model(y_val.values, val_pred, 'HAR-V')
    test_metrics = evaluate_model(y_test.values, test_pred, 'HAR-V')
    
    training_time = time.time() - start_time
    
    # Print results
    print("\nTrain Performance:")
    print(f"  RMSE:  {train_metrics['rmse']:.6f}")
    print(f"  MAE:   {train_metrics['mae']:.6f}")
    print(f"  QLIKE: {train_metrics['qlike']:.6f}")
    
    print("\nValidation Performance:")
    print(f"  RMSE:  {val_metrics['rmse']:.6f}")
    print(f"  MAE:   {val_metrics['mae']:.6f}")
    print(f"  QLIKE: {val_metrics['qlike']:.6f}")
    
    print("\nTest Performance:")
    print(f"  RMSE:  {test_metrics['rmse']:.6f}")
    print(f"  MAE:   {test_metrics['mae']:.6f}")
    print(f"  QLIKE: {test_metrics['qlike']:.6f}")
    
    print(f"\nTraining time: {training_time:.1f} seconds")
    
    print("\nHAR-V Coefficients:")
    for feature, coef in zip(har_features, model.coef_):
        print(f"  {feature}: {coef:.6f}")
    print(f"  Intercept: {model.intercept_:.6f}")
    
    print("\nNotes: Linear regression on daily/weekly/monthly realized volatility components.")
    
    return train_metrics, val_metrics, test_metrics, model

# ============================================================================
# MODEL 3: LightGBM
# ============================================================================

def train_lightgbm(train_df, val_df, test_df):
    """
    Train LightGBM model using all features.
    """
    
    print("\n" + "="*80)
    print("MODEL 3: LightGBM")
    print("="*80)
    
    start_time = time.time()
    
    # Get all features (exclude metadata and target)
    exclude_cols = ['date', 'ticker', 'target_vol', 'open', 'high', 'low', 'close', 'volume']
    feature_cols = [col for col in train_df.columns if col not in exclude_cols]
    
    # Prepare data
    X_train = train_df[feature_cols]
    y_train = train_df['target_vol']
    
    X_val = val_df[feature_cols]
    y_val = val_df['target_vol']
    
    X_test = test_df[feature_cols]
    y_test = test_df['target_vol']
    
    # Remove rows with NaN target
    train_mask = ~y_train.isna()
    X_train = X_train[train_mask]
    y_train = y_train[train_mask]
    
    val_mask = ~y_val.isna()
    X_val = X_val[val_mask]
    y_val = y_val[val_mask]
    
    test_mask = ~y_test.isna()
    X_test = X_test[test_mask]
    y_test = y_test[test_mask]
    
    # Fill remaining NaN in features with 0
    X_train = X_train.fillna(0)
    X_val = X_val.fillna(0)
    X_test = X_test.fillna(0)
    
    print(f"  Training on {len(X_train):,} samples with {len(feature_cols)} features...")
    
    # Train LightGBM
    model = LGBMRegressor(
        n_estimators=500,
        max_depth=5,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric='rmse',
        callbacks=[lambda env: None]  # Suppress output
    )
    
    # Predictions
    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)
    
    # Clip predictions
    train_pred = np.maximum(train_pred, 0)
    val_pred = np.maximum(val_pred, 0)
    test_pred = np.maximum(test_pred, 0)
    
    # Evaluate
    train_metrics = evaluate_model(y_train.values, train_pred, 'LightGBM')
    val_metrics = evaluate_model(y_val.values, val_pred, 'LightGBM')
    test_metrics = evaluate_model(y_test.values, test_pred, 'LightGBM')
    
    training_time = time.time() - start_time
    
    # Print results
    print("\nTrain Performance:")
    print(f"  RMSE:  {train_metrics['rmse']:.6f}")
    print(f"  MAE:   {train_metrics['mae']:.6f}")
    print(f"  QLIKE: {train_metrics['qlike']:.6f}")
    
    print("\nValidation Performance:")
    print(f"  RMSE:  {val_metrics['rmse']:.6f}")
    print(f"  MAE:   {val_metrics['mae']:.6f}")
    print(f"  QLIKE: {val_metrics['qlike']:.6f}")
    
    print("\nTest Performance:")
    print(f"  RMSE:  {test_metrics['rmse']:.6f}")
    print(f"  MAE:   {test_metrics['mae']:.6f}")
    print(f"  QLIKE: {test_metrics['qlike']:.6f}")
    
    print(f"\nTraining time: {training_time:.1f} seconds")
    
    print("\nHyperparameters used:")
    print(f"  n_estimators: {model.n_estimators}")
    print(f"  max_depth: {model.max_depth}")
    print(f"  learning_rate: {model.learning_rate}")
    print(f"  num_leaves: {model.num_leaves}")
    
    # Feature importance
    importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nFeature importance (top 10):")
    for i, row in importance.head(10).iterrows():
        print(f"  {row['feature']:<25} {row['importance']:.4f}")
    
    print("\nNotes: Gradient boosting with all 28 features.")
    
    return train_metrics, val_metrics, test_metrics, model, importance

# ============================================================================
# COMPARISON & ANALYSIS
# ============================================================================

def print_comparison(garch_metrics, harv_metrics, lgbm_metrics):
    """Print comparison table."""
    
    print("\n" + "="*80)
    print("COMPARISON TABLE")
    print("="*80)
    
    # Create comparison dataframe
    results = []
    for model_name, metrics in [('GARCH', garch_metrics), 
                                  ('HAR-V', harv_metrics), 
                                  ('LightGBM', lgbm_metrics)]:
        results.append({
            'Model': model_name,
            'Train RMSE': metrics[0]['rmse'],
            'Val RMSE': metrics[1]['rmse'],
            'Test RMSE': metrics[2]['rmse'],
            'Train QLIKE': metrics[0]['qlike'],
            'Val QLIKE': metrics[1]['qlike'],
            'Test QLIKE': metrics[2]['qlike']
        })
    
    df = pd.DataFrame(results)
    
    print(df.to_string(index=False, float_format=lambda x: f'{x:.6f}'))
    
    # Find best model
    best_model = df.loc[df['Val RMSE'].idxmin(), 'Model']
    print(f"\nBest model: {best_model} (based on validation RMSE)")
    
    return df

def print_observations(comparison_df):
    """Print key observations."""
    
    print("\n" + "="*80)
    print("OBSERVATIONS")
    print("="*80)
    
    # Best model
    best_model = comparison_df.loc[comparison_df['Val RMSE'].idxmin(), 'Model']
    print(f"\n✓ Best model on validation: {best_model}")
    
    # Overfitting check
    print("\n✓ Overfitting analysis:")
    for _, row in comparison_df.iterrows():
        train_val_ratio = row['Val RMSE'] / row['Train RMSE']
        status = "Good" if train_val_ratio < 1.5 else "⚠️ Possible overfit"
        print(f"  {row['Model']}: Val/Train RMSE ratio = {train_val_ratio:.2f}x ({status})")
    
    # Regime consistency
    print("\n✓ Regime consistency (Val vs Test):")
    for _, row in comparison_df.iterrows():
        val_test_diff = abs(row['Test RMSE'] - row['Val RMSE']) / row['Val RMSE'] * 100
        status = "Consistent" if val_test_diff < 20 else "⚠️ Different regime"
        print(f"  {row['Model']}: {val_test_diff:.1f}% difference ({status})")
    
    print("\n" + "="*80 + "\n")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print("\n" + "="*80)
    print("MODEL TRAINING RESULTS - OPTION A (Simple Backtesting)")
    print("="*80)
    
    # Load data
    print("\nLoading feature data...")
    train = pd.read_parquet(INPUT_DIR / "train_features_v2.parquet")
    val = pd.read_parquet(INPUT_DIR / "val_features_v2.parquet")
    test = pd.read_parquet(INPUT_DIR / "test_features_v2.parquet")
    
    print(f"\nTraining: 2015-2022 ({len(train):,} rows)")
    print(f"Validation: 2023 ({len(val):,} rows)")
    print(f"Test: 2024-2025 ({len(test):,} rows)")
    
    # Train models
    garch_results = train_garch(train, val, test)
    harv_results = train_harv(train, val, test)
    lgbm_results = train_lightgbm(train, val, test)
    
    # Comparison
    comparison_df = print_comparison(
        garch_results[:3],
        harv_results[:3],
        lgbm_results[:3]
    )
    
    # Observations
    print_observations(comparison_df)
    
    # Save results
    comparison_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    print(f"✓ Results saved to: {OUTPUT_DIR / 'model_comparison.csv'}")

if __name__ == "__main__":
    main()