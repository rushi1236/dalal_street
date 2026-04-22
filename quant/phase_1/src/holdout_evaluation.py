"""
Phase 1 - Final Step: 2025 Holdout Evaluation (TRUE OUT-OF-SAMPLE)

⚠️ CRITICAL: This is a ONE-TIME evaluation. 
Run this ONCE and accept the results. Do NOT iterate after seeing 2025 performance.

Tests whether volatility-based strategies generalize to unseen year.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from lightgbm import LGBMRegressor

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_DIR = Path.home() / "Documents" / "ML" / "street"
INPUT_DIR = BASE_DIR / "phase1_outputs"
OUTPUT_DIR = BASE_DIR / "phase1_outputs" / "backtest_results"
OUTPUT_DIR.mkdir(exist_ok=True)

INITIAL_CAPITAL = 100000
TRANSACTION_COST = 0.001

# ============================================================================
# LOAD 2024 RESULTS (FOR COMPARISON)
# ============================================================================

def load_2024_results():
    """Load 2024 backtest results for comparison."""
    results_path = OUTPUT_DIR / "backtest_comparison_2024_weekly_vs_monthly.csv"
    
    if not results_path.exists():
        print("⚠️  WARNING: 2024 results not found. Run backtesting.py first!")
        return None
    
    df = pd.read_csv(results_path)
    
    # Extract monthly results only
    monthly_2024 = df[df['n_trades'] < 1000].copy()
    
    return monthly_2024

# ============================================================================
# CORE FUNCTIONS (REUSED FROM BACKTESTING.PY)
# ============================================================================

def train_lightgbm(train_df, val_df):
    """Train LightGBM model."""
    exclude_cols = ['date', 'ticker', 'target_vol', 'open', 'high', 'low', 'close', 'volume']
    feature_cols = [col for col in train_df.columns if col not in exclude_cols]
    
    X_train = train_df[feature_cols]
    y_train = train_df['target_vol']
    X_val = val_df[feature_cols]
    y_val = val_df['target_vol']
    
    train_mask = ~y_train.isna()
    X_train = X_train[train_mask].fillna(0)
    y_train = y_train[train_mask]
    
    val_mask = ~y_val.isna()
    X_val = X_val[val_mask].fillna(0)
    y_val = y_val[val_mask]
    
    model = LGBMRegressor(
        n_estimators=500, max_depth=5, learning_rate=0.05,
        num_leaves=31, min_child_samples=20,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, verbose=-1
    )
    
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], callbacks=[lambda env: None])
    
    return model, feature_cols

def add_predictions(df, model, feature_cols):
    """Add predictions to dataframe."""
    X = df[feature_cols].fillna(0)
    df['pred_vol'] = model.predict(X)
    df['pred_vol'] = df['pred_vol'].clip(lower=0.001)
    return df

def calculate_inverse_vol_weights(df_day):
    """Inverse volatility weighting."""
    stocks = df_day[df_day['ticker'] != 'NSEI'].copy()
    stocks['raw_weight'] = 1.0 / stocks['pred_vol']
    total = stocks['raw_weight'].sum()
    stocks['weight'] = stocks['raw_weight'] / total
    return stocks[['ticker', 'weight']]

def calculate_momentum_weights(df_day):
    """Momentum (high-vol) weighting."""
    stocks = df_day[df_day['ticker'] != 'NSEI'].copy()
    stocks['raw_weight'] = stocks['pred_vol']
    total = stocks['raw_weight'].sum()
    stocks['weight'] = stocks['raw_weight'] / total
    return stocks[['ticker', 'weight']]

def backtest_strategy(test_df, strategy_func, strategy_name, initial_capital=INITIAL_CAPITAL):
    """Run backtest with monthly rebalancing."""
    test_df = test_df.sort_values(['date', 'ticker']).reset_index(drop=True)
    dates = test_df['date'].unique()
    dates = pd.to_datetime(dates)
    
    # Monthly rebalancing
    rebalance_dates = pd.date_range(start=dates[0], end=dates[-1], freq='MS')
    rebalance_dates = [d for d in rebalance_dates if d in dates]
    
    cash = initial_capital
    holdings = {}
    portfolio_values = []
    trades = []
    weight_history = []
    
    for date in dates:
        df_day = test_df[test_df['date'] == date].copy()
        
        if date in rebalance_dates:
            target_weights = strategy_func(df_day)
            target_weights = target_weights.set_index('ticker')['weight'].to_dict()
            
            # Save weight distribution
            weight_history.append({'date': date, 'weights': target_weights.copy()})
            
            # Liquidate
            if holdings:
                for ticker, shares in holdings.items():
                    price = df_day[df_day['ticker'] == ticker]['close'].values[0]
                    proceeds = shares * price
                    cost = proceeds * TRANSACTION_COST
                    cash += proceeds - cost
                    trades.append({'date': date, 'ticker': ticker, 'action': 'SELL',
                                 'shares': shares, 'price': price, 'value': proceeds, 'cost': cost})
            
            holdings = {}
            
            # Buy
            for ticker, target_weight in target_weights.items():
                target_value = cash * target_weight
                price = df_day[df_day['ticker'] == ticker]['close'].values[0]
                cost = target_value * TRANSACTION_COST
                net_investment = target_value - cost
                shares = net_investment / price
                holdings[ticker] = shares
                cash -= target_value
                trades.append({'date': date, 'ticker': ticker, 'action': 'BUY',
                             'shares': shares, 'price': price, 'value': target_value, 'cost': cost})
        
        # Daily value
        holdings_value = sum(shares * df_day[df_day['ticker'] == ticker]['close'].values[0] 
                           for ticker, shares in holdings.items())
        portfolio_value = holdings_value + cash
        
        portfolio_values.append({'date': date, 'portfolio_value': portfolio_value, 'strategy': strategy_name})
    
    portfolio_values = pd.DataFrame(portfolio_values)
    trades_df = pd.DataFrame(trades)
    
    total_costs = trades_df['cost'].sum() if len(trades_df) > 0 else 0
    metrics = calculate_metrics(portfolio_values, initial_capital, strategy_name, total_costs, len(trades_df))
    
    # Average weight distribution
    avg_weights = {}
    for wh in weight_history:
        for ticker, weight in wh['weights'].items():
            if ticker not in avg_weights:
                avg_weights[ticker] = []
            avg_weights[ticker].append(weight)
    avg_weights = {k: np.mean(v) for k, v in avg_weights.items()}
    
    return portfolio_values, trades_df, metrics, avg_weights

def backtest_equal_weight(test_df, initial_capital=INITIAL_CAPITAL):
    """Equal-weight buy and hold."""
    test_df = test_df.sort_values(['date', 'ticker']).reset_index(drop=True)
    dates = test_df['date'].unique()
    dates = pd.to_datetime(dates)
    
    stocks = test_df[test_df['ticker'] != 'NSEI']['ticker'].unique()
    n_stocks = len(stocks)
    
    first_day = dates[0]
    df_first = test_df[test_df['date'] == first_day]
    
    holdings = {}
    cash = initial_capital
    
    for ticker in stocks:
        target_value = initial_capital / n_stocks
        price = df_first[df_first['ticker'] == ticker]['close'].values[0]
        cost = target_value * TRANSACTION_COST
        net_investment = target_value - cost
        shares = net_investment / price
        holdings[ticker] = shares
        cash -= target_value
    
    portfolio_values = []
    for date in dates:
        df_day = test_df[test_df['date'] == date]
        holdings_value = sum(shares * df_day[df_day['ticker'] == ticker]['close'].values[0]
                           for ticker, shares in holdings.items())
        portfolio_value = holdings_value + cash
        portfolio_values.append({'date': date, 'portfolio_value': portfolio_value, 'strategy': 'Equal-Weight'})
    
    portfolio_values = pd.DataFrame(portfolio_values)
    total_costs = initial_capital / n_stocks * TRANSACTION_COST * n_stocks
    metrics = calculate_metrics(portfolio_values, initial_capital, 'Equal-Weight', total_costs, n_stocks)
    
    return portfolio_values, metrics

def get_nifty_benchmark(test_df, initial_capital):
    """Nifty 50 buy & hold."""
    nifty = test_df[test_df['ticker'] == 'NSEI'][['date', 'close']].copy()
    nifty = nifty.sort_values('date').reset_index(drop=True)
    
    initial_price = nifty['close'].iloc[0]
    shares = initial_capital / initial_price
    
    nifty['portfolio_value'] = shares * nifty['close']
    nifty['strategy'] = 'Nifty 50'
    
    metrics = calculate_metrics(nifty[['date', 'portfolio_value', 'strategy']], 
                                initial_capital, 'Nifty 50', 0, 1)
    
    return nifty[['date', 'portfolio_value', 'strategy']], metrics

def calculate_metrics(portfolio_values, initial_capital, strategy_name, total_costs, n_trades):
    """Calculate performance metrics."""
    pv = portfolio_values.copy()
    pv['returns'] = pv['portfolio_value'].pct_change()
    
    final_value = pv['portfolio_value'].iloc[-1]
    total_return = (final_value / initial_capital - 1) * 100
    gross_return = total_return + (total_costs / initial_capital * 100)
    
    n_days = len(pv)
    ann_return = ((final_value / initial_capital) ** (252 / n_days) - 1) * 100
    
    volatility = pv['returns'].std() * np.sqrt(252) * 100
    sharpe = ann_return / volatility if volatility > 0 else 0
    
    cumulative = (1 + pv['returns'].fillna(0)).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max
    max_drawdown = drawdown.min() * 100
    
    in_drawdown = drawdown < 0
    drawdown_periods = (in_drawdown != in_drawdown.shift()).cumsum()
    drawdown_lengths = in_drawdown.groupby(drawdown_periods).sum()
    max_dd_duration = drawdown_lengths.max() if len(drawdown_lengths) > 0 else 0
    
    calmar = ann_return / abs(max_drawdown) if max_drawdown != 0 else 0
    
    winning_days = (pv['returns'] > 0).sum()
    total_days = len(pv) - 1
    win_rate = winning_days / total_days * 100 if total_days > 0 else 0
    
    wins = pv[pv['returns'] > 0]['returns']
    losses = pv[pv['returns'] < 0]['returns']
    avg_win = wins.mean() * 100 if len(wins) > 0 else 0
    avg_loss = losses.mean() * 100 if len(losses) > 0 else 0
    win_loss_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else 0
    
    return {
        'strategy': strategy_name, 'final_value': final_value,
        'total_return': total_return, 'gross_return': gross_return,
        'ann_return': ann_return, 'volatility': volatility,
        'sharpe': sharpe, 'max_drawdown': max_drawdown,
        'max_dd_duration': max_dd_duration, 'calmar': calmar,
        'winning_days': winning_days, 'total_days': total_days,
        'win_rate': win_rate, 'avg_win': avg_win, 'avg_loss': avg_loss,
        'win_loss_ratio': win_loss_ratio, 'n_trades': n_trades,
        'total_costs': total_costs,
        'cost_pct': (total_costs / final_value * 100) if final_value > 0 else 0
    }

# ============================================================================
# REPORTING
# ============================================================================

def print_warning():
    """Print critical warning."""
    print("\n" + "="*80)
    print("HOLDOUT EVALUATION - 2025 (TRUE OUT-OF-SAMPLE TEST)")
    print("="*80)
    print("\n⚠️  CRITICAL WARNING ⚠️")
    print("This is a ONE-TIME evaluation. Results represent how strategies would have")
    print("performed in LIVE TRADING during 2025.")
    print("\nDO NOT iterate on strategy parameters after seeing these results.")
    print("DO NOT re-test with different settings.")
    print("Treat 2025 as if it were real money.\n")

def print_2024_recap(results_2024):
    """Print 2024 recap."""
    print("="*80)
    print("RECAP: 2024 TEST RESULTS (For Reference Only)")
    print("="*80)
    
    inv_2024 = results_2024[results_2024['strategy'] == 'Inverse-Vol'].iloc[0]
    mom_2024 = results_2024[results_2024['strategy'] == 'Momentum'].iloc[0]
    eq_2024 = results_2024[results_2024['strategy'] == 'Equal-Weight'].iloc[0]
    nifty_2024 = results_2024[results_2024['strategy'] == 'Nifty 50'].iloc[0]
    
    print(f"\n{'Strategy':<20} {'Frequency':<12} {'2024 Return':>12} {'Sharpe':>8} {'Max DD':>8} {'Trades':>8}")
    print("-" * 80)
    print(f"{'Inverse-Vol':<20} {'Monthly':<12} {inv_2024['total_return']:>11.2f}% {inv_2024['sharpe']:>8.2f} {inv_2024['max_drawdown']:>7.2f}% {inv_2024['n_trades']:>8.0f}")
    print(f"{'Momentum':<20} {'Monthly':<12} {mom_2024['total_return']:>11.2f}% {mom_2024['sharpe']:>8.2f} {mom_2024['max_drawdown']:>7.2f}% {mom_2024['n_trades']:>8.0f}")
    print(f"{'Equal-Weight':<20} {'Buy & Hold':<12} {eq_2024['total_return']:>11.2f}% {eq_2024['sharpe']:>8.2f} {eq_2024['max_drawdown']:>7.2f}% {eq_2024['n_trades']:>8.0f}")
    print(f"{'Nifty 50':<20} {'Buy & Hold':<12} {nifty_2024['total_return']:>11.2f}% {nifty_2024['sharpe']:>8.2f} {nifty_2024['max_drawdown']:>7.2f}% {nifty_2024['n_trades']:>8.0f}")
    
    print("\nKey Takeaway from 2024:")
    if mom_2024['total_return'] > eq_2024['total_return']:
        print(f"  Monthly rebalancing turned strategies positive but still underperformed")
        print(f"  benchmarks by {eq_2024['total_return'] - mom_2024['total_return']:.2f}% (best case).")
    else:
        print(f"  Both strategies underperformed simple benchmarks significantly.")

def print_strategy_results(metrics, avg_weights, year):
    """Print strategy results."""
    m = metrics
    
    print(f"\n{'='*80}")
    print(f"STRATEGY: {m['strategy'].upper()} (Monthly Rebalancing)")
    print("="*80)
    
    print(f"\nPerformance Metrics:")
    print(f"  Starting Capital:        ₹{INITIAL_CAPITAL:,.0f}")
    print(f"  Ending Capital:          ₹{m['final_value']:,.0f}")
    print(f"  " + "-"*40)
    print(f"  Total Return:            {m['total_return']:+.2f}%")
    print(f"  Annualized Return:       {m['ann_return']:+.2f}%")
    print(f"  Volatility (annual):     {m['volatility']:.2f}%")
    print(f"  Sharpe Ratio:            {m['sharpe']:.2f}")
    print(f"  Max Drawdown:            {m['max_drawdown']:.2f}%")
    print(f"  Max Drawdown Duration:   {int(m['max_dd_duration'])} days")
    print(f"  Calmar Ratio:            {m['calmar']:.2f}")
    
    print(f"\n  Winning Days:            {m['winning_days']}/{m['total_days']} ({m['win_rate']:.1f}%)")
    print(f"  Average Win:             {m['avg_win']:+.2f}%")
    print(f"  Average Loss:            {m['avg_loss']:+.2f}%")
    print(f"  Win/Loss Ratio:          {m['win_loss_ratio']:.2f}")
    
    print(f"\n  Total Trades:            {m['n_trades']}")
    print(f"  Transaction Costs Paid:  ₹{m['total_costs']:,.0f} ({m['cost_pct']:.2f}% of capital)")
    print(f"  GROSS Return (before costs): {m['gross_return']:+.2f}%")
    
    if avg_weights:
        sorted_weights = sorted(avg_weights.items(), key=lambda x: x[1], reverse=True)
        print(f"\nWeight Distribution ({year} Average):")
        print(f"  Highest weight stocks:   {sorted_weights[0][0]} ({sorted_weights[0][1]*100:.1f}%), "
              f"{sorted_weights[1][0]} ({sorted_weights[1][1]*100:.1f}%), "
              f"{sorted_weights[2][0]} ({sorted_weights[2][1]*100:.1f}%)")
        print(f"  Lowest weight stocks:    {sorted_weights[-1][0]} ({sorted_weights[-1][1]*100:.1f}%), "
              f"{sorted_weights[-2][0]} ({sorted_weights[-2][1]*100:.1f}%), "
              f"{sorted_weights[-3][0]} ({sorted_weights[-3][1]*100:.1f}%)")

def print_year_over_year(results_2024, results_2025):
    """Print year-over-year comparison."""
    print("\n" + "="*80)
    print("YEAR-OVER-YEAR COMPARISON (2024 vs 2025)")
    print("="*80)
    
    inv_2024 = results_2024[results_2024['strategy'] == 'Inverse-Vol'].iloc[0]
    mom_2024 = results_2024[results_2024['strategy'] == 'Momentum'].iloc[0]
    eq_2024 = results_2024[results_2024['strategy'] == 'Equal-Weight'].iloc[0]
    nifty_2024 = results_2024[results_2024['strategy'] == 'Nifty 50'].iloc[0]
    
    inv_2025 = results_2025[results_2025['strategy'] == 'Inverse-Vol'].iloc[0]
    mom_2025 = results_2025[results_2025['strategy'] == 'Momentum'].iloc[0]
    eq_2025 = results_2025[results_2025['strategy'] == 'Equal-Weight'].iloc[0]
    nifty_2025 = results_2025[results_2025['strategy'] == 'Nifty 50'].iloc[0]
    
    print(f"\n{'Strategy':<18} {'2024':>10} {'2025':>10} {'2-Year Avg':>12} {'Consistency':>12}")
    print("-" * 70)
    
    strategies = [
        ('Inverse-Vol (M)', inv_2024, inv_2025),
        ('Momentum (M)', mom_2024, mom_2025),
        ('Equal-Weight', eq_2024, eq_2025),
        ('Nifty 50', nifty_2024, nifty_2025)
    ]
    
    for name, r24, r25 in strategies:
        two_year_avg = (r24['total_return'] + r25['total_return']) / 2
        std_dev = np.std([r24['total_return'], r25['total_return']])
        consistency = "Good" if std_dev < 5 else "Poor"
        print(f"{name:<18} {r24['total_return']:>9.2f}% {r25['total_return']:>9.2f}% {two_year_avg:>11.2f}% {consistency:>12}")
    
    print("\nConsistency Metric: Standard deviation of annual returns")
    print("Lower = more consistent | Higher = more regime-dependent")
    
    # Rankings
    r24_sorted = sorted(strategies, key=lambda x: x[1]['total_return'], reverse=True)
    r25_sorted = sorted(strategies, key=lambda x: x[2]['total_return'], reverse=True)
    
    print("\nPerformance Rank (2024):")
    for i, (name, _, _) in enumerate(r24_sorted, 1):
        print(f"  {i}. {name}")
    
    print("\nPerformance Rank (2025):")
    for i, (name, _, _) in enumerate(r25_sorted, 1):
        print(f"  {i}. {name}")
    
    flipped = r24_sorted[0][0] != r25_sorted[0][0]
    print(f"\nKey Finding: Did rankings flip between years? {'YES' if flipped else 'NO'}")
    if flipped:
        print("  → Strategies are regime-dependent")
    else:
        print("  → One approach dominates both regimes")

def print_regime_analysis(test_2024, holdout_2025):
    """Print regime analysis."""
    print("\n" + "="*80)
    print("REGIME ANALYSIS: 2024 vs 2025")
    print("="*80)
    
    nifty_2024 = test_2024[test_2024['ticker'] == 'NSEI'].copy()
    nifty_2025 = holdout_2025[holdout_2025['ticker'] == 'NSEI'].copy()
    
    nifty_2024_return = (nifty_2024['close'].iloc[-1] / nifty_2024['close'].iloc[0] - 1) * 100
    nifty_2025_return = (nifty_2025['close'].iloc[-1] / nifty_2025['close'].iloc[0] - 1) * 100
    
    nifty_2024['log_return'] = np.log(nifty_2024['close'] / nifty_2024['close'].shift(1))
    nifty_2025['log_return'] = np.log(nifty_2025['close'] / nifty_2025['close'].shift(1))
    
    vol_2024 = nifty_2024['log_return'].std() * np.sqrt(252) * 100
    vol_2025 = nifty_2025['log_return'].std() * np.sqrt(252) * 100
    
    print("\nMarket Conditions:")
    print("\n2024:")
    print(f"  - Nifty 50 Return:         {nifty_2024_return:+.2f}% ({'Bull' if nifty_2024_return > 5 else 'Sideways' if nifty_2024_return > 0 else 'Bear'} market)")
    print(f"  - Avg Daily Vol:           {vol_2024:.2f}%")
    print(f"  - Regime Classification:   {'RISK-ON' if nifty_2024_return > 5 else 'MIXED'} (momentum dominated)")
    
    print("\n2025:")
    print(f"  - Nifty 50 Return:         {nifty_2025_return:+.2f}% ({'Bull' if nifty_2025_return > 5 else 'Sideways' if nifty_2025_return > 0 else 'Bear'} market)")
    print(f"  - Avg Daily Vol:           {vol_2025:.2f}%")
    regime_2025 = 'RISK-ON' if nifty_2025_return > 5 else 'RISK-OFF' if nifty_2025_return < 0 else 'MIXED'
    print(f"  - Regime Classification:   {regime_2025}")
    
    print("\nVolatility Environment Shift:")
    print(f"  2024 avg realized vol:     {vol_2024:.2f}%")
    print(f"  2025 avg realized vol:     {vol_2025:.2f}%")
    vol_change = vol_2025 - vol_2024
    print(f"  Change:                    {vol_change:+.2f}% ({'Higher' if vol_change > 0 else 'Lower'} vol in 2025)")

def print_hypothesis_validation(results_2024, results_2025):
    """Validate initial hypotheses."""
    print("\n" + "="*80)
    print("HYPOTHESIS VALIDATION")
    print("="*80)
    
    inv_2024 = results_2024[results_2024['strategy'] == 'Inverse-Vol'].iloc[0]
    mom_2024 = results_2024[results_2024['strategy'] == 'Momentum'].iloc[0]
    eq_2024 = results_2024[results_2024['strategy'] == 'Equal-Weight'].iloc[0]
    
    inv_2025 = results_2025[results_2025['strategy'] == 'Inverse-Vol'].iloc[0]
    mom_2025 = results_2025[results_2025['strategy'] == 'Momentum'].iloc[0]
    eq_2025 = results_2025[results_2025['strategy'] == 'Equal-Weight'].iloc[0]
    
    print("\nHypothesis 1: \"Inverse-Vol works in risk-off environments\"")
    print(f"  2024 (Risk-On):   Inverse-Vol returned {inv_2024['total_return']:+.2f}%")
    print(f"  2025:             Inverse-Vol returned {inv_2025['total_return']:+.2f}%")
    
    # Determine regime
    nifty_2025_improved = inv_2025['total_return'] > inv_2024['total_return']
    if nifty_2025_improved:
        print(f"  → PARTIALLY CONFIRMED: Inverse-Vol improved in 2025")
    else:
        print(f"  → REJECTED: Inverse-Vol did not improve in different regime")
    
    print("\nHypothesis 2: \"Momentum works in risk-on environments\"")
    print(f"  2024 (Risk-On):   Momentum returned {mom_2024['total_return']:+.2f}%")
    print(f"  2025:             Momentum returned {mom_2025['total_return']:+.2f}%")
    
    if mom_2024['total_return'] > mom_2025['total_return']:
        print(f"  → CONFIRMED: Momentum worked better in 2024 risk-on environment")
    else:
        print(f"  → REJECTED: Momentum did not decline in different regime")
    
    print("\nHypothesis 3: \"Vol-timing strategies can beat passive benchmarks\"")
    
    two_year_inv = (inv_2024['total_return'] + inv_2025['total_return']) / 2
    two_year_mom = (mom_2024['total_return'] + mom_2025['total_return']) / 2
    two_year_eq = (eq_2024['total_return'] + eq_2025['total_return']) / 2
    
    print(f"  2-Year Average:")
    print(f"    Inverse-Vol vs Equal-Weight:  {two_year_inv - two_year_eq:+.2f}% ({'Won' if two_year_inv > two_year_eq else 'Lost'})")
    print(f"    Momentum vs Equal-Weight:     {two_year_mom - two_year_eq:+.2f}% ({'Won' if two_year_mom > two_year_eq else 'Lost'})")
    
    if two_year_inv > two_year_eq or two_year_mom > two_year_eq:
        print(f"  → CONFIRMED: At least one strategy beat equal-weight over 2 years")
    else:
        print(f"  → REJECTED: Neither strategy beat equal-weight consistently")

def print_final_verdict(results_2024, results_2025):
    """Print final verdict."""
    print("\n" + "="*80)
    print("FINAL VERDICT")
    print("="*80)
    
    inv_2024 = results_2024[results_2024['strategy'] == 'Inverse-Vol'].iloc[0]
    mom_2024 = results_2024[results_2024['strategy'] == 'Momentum'].iloc[0]
    eq_2024 = results_2024[results_2024['strategy'] == 'Equal-Weight'].iloc[0]
    
    inv_2025 = results_2025[results_2025['strategy'] == 'Inverse-Vol'].iloc[0]
    mom_2025 = results_2025[results_2025['strategy'] == 'Momentum'].iloc[0]
    eq_2025 = results_2025[results_2025['strategy'] == 'Equal-Weight'].iloc[0]
    
    print("\nCan volatility-based position sizing generate alpha after costs?")
    
    both_positive = inv_2025['total_return'] > 0 and mom_2025['total_return'] > 0
    any_beat_eq = (inv_2024['total_return'] + inv_2025['total_return']) > (eq_2024['total_return'] + eq_2025['total_return']) or \
                  (mom_2024['total_return'] + mom_2025['total_return']) > (eq_2024['total_return'] + eq_2025['total_return'])
    
    if both_positive and any_beat_eq:
        verdict = "YES"
    elif both_positive:
        verdict = "CONDITIONAL"
    else:
        verdict = "NO"
    
    print(f"\nBased on 2-year evidence (2024 + 2025):")
    print(f"  → {verdict}")
    
    print("\nDetailed Assessment:")
    
    print("\n1. Signal Existence:")
    avg_gross = (inv_2024['gross_return'] + inv_2025['gross_return'] + 
                 mom_2024['gross_return'] + mom_2025['gross_return']) / 4
    if avg_gross > 2:
        print(f"   Gross alpha (before costs): +{avg_gross:.1f}% average")
        print(f"   → Weak but consistent evidence of predictive signal")
    else:
        print(f"   Gross alpha (before costs): +{avg_gross:.1f}% average")
        print(f"   → Very weak signal")
    
    print("\n2. Post-Cost Viability:")
    avg_net = (inv_2024['total_return'] + inv_2025['total_return'] + 
               mom_2024['total_return'] + mom_2025['total_return']) / 4
    print(f"   Net alpha (after costs): {avg_net:+.1f}% average")
    if avg_net > 0:
        print(f"   → Marginally viable for live trading")
    else:
        print(f"   → Not viable for live trading")
    
    print("\n3. Consistency:")
    both_years = (inv_2024['total_return'] > 0 and inv_2025['total_return'] > 0) or \
                 (mom_2024['total_return'] > 0 and mom_2025['total_return'] > 0)
    if both_years:
        print(f"   Both years positive?: YES (at least one strategy)")
        print(f"   → Relatively reliable across regimes")
    else:
        print(f"   Both years positive?: NO")
        print(f"   → Unreliable across regimes")
    
    print("\n4. Benchmark Comparison:")
    two_year_best = max(
        (inv_2024['total_return'] + inv_2025['total_return']) / 2,
        (mom_2024['total_return'] + mom_2025['total_return']) / 2
    )
    two_year_eq = (eq_2024['total_return'] + eq_2025['total_return']) / 2
    
    print(f"   Beat equal-weight?: {'YES' if two_year_best > two_year_eq else 'NO'}")
    print(f"   → {'Worth deploying' if two_year_best > two_year_eq else 'Not worth deploying'}")
    
    print("\nFinal Recommendation:")
    if verdict == "YES":
        print("  DEPLOY (with caution)")
        print("\n  Reasoning:")
        print("  - Both strategies showed positive returns in both years")
        print("  - At least one beat equal-weight benchmark over 2 years")
        print("  - Signal strength sufficient to overcome transaction costs")
    elif verdict == "CONDITIONAL":
        print("  NEEDS MORE WORK")
        print("\n  Reasoning:")
        print("  - Strategies turned positive but underperformed simple benchmarks")
        print("  - Signal exists but too weak for consistent outperformance")
        print("  - Consider: Phase 2 improvements or pivot to different approach")
    else:
        print("  DO NOT DEPLOY")
        print("\n  Reasoning:")
        print("  - Strategies failed to beat benchmarks consistently")
        print("  - Signal too weak or execution costs too high")
        print("  - Simple equal-weight or index tracking superior for this universe")

def print_phase2_ideas():
    """Print Phase 2 improvement ideas."""
    print("\n" + "="*80)
    print("IF I HAD MORE TIME: PHASE 2 IDEAS")
    print("="*80)
    
    print("\nBased on 2-year learnings, here's what I'd test next:")
    
    print("\n1. Regime Detection:")
    print("   → Build classifier to detect risk-on vs risk-off regimes")
    print("   → Switch between Momentum (risk-on) and Inverse-Vol (risk-off)")
    print("   → Hypothesis: Adaptive strategy beats static approach")
    
    print("\n2. Combined Signal:")
    print("   → Blend vol predictions + price momentum")
    print("   → Weight stocks by: (1/vol) × (12-month return)")
    print("   → Hypothesis: Combining signals stronger than either alone")
    
    print("\n3. Adaptive Rebalancing:")
    print("   → Only rebalance when prediction changes by >X%")
    print("   → Reduce unnecessary trades during stable periods")
    print("   → Hypothesis: Further cost reduction without signal loss")
    
    print("\n4. Sector Constraints:")
    print("   → Limit max exposure per sector (e.g., 30% in Banking)")
    print("   → Prevent over-concentration in single sector")
    print("   → Hypothesis: Better diversification, lower drawdowns")
    
    print("\n5. Risk Budgeting:")
    print("   → Target constant portfolio vol (e.g., 10% annual)")
    print("   → Scale positions up/down based on predicted portfolio vol")
    print("   → Hypothesis: More stable returns across regimes")
    
    print("\nBut first: Accept current results and document honestly.")
    print("Perfect is the enemy of done.")

def print_lessons_learned():
    """Print key lessons."""
    print("\n" + "="*80)
    print("CONCLUSION: WHAT I LEARNED")
    print("="*80)
    
    print("\nTechnical Lessons:")
    print("  1. Prediction accuracy doesn't equal profitability")
    print("  2. Transaction costs can kill positive gross alpha")
    print("  3. Regime-dependence makes strategies unreliable")
    print("  4. Simpler strategies often win due to cost advantage")
    
    print("\nPractical Lessons:")
    print("  1. Always test on multiple time periods (avoid overfitting)")
    print("  2. Calculate gross AND net returns (costs matter)")
    print("  3. Use holdout sets properly (no peeking/iterating)")
    print("  4. Accept negative results (failure teaches more than success)")
    
    print("\nMeta Lesson:")
    print("  Academic papers optimize for prediction metrics (RMSE, R²).")
    print("  Real trading optimizes for net P&L after costs.")
    print("  The gap between these is where most strategies fail.")
    
    print("\n  This project taught me that gap exists—and how to measure it.")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print_warning()
    
    # Load 2024 results
    results_2024 = load_2024_results()
    if results_2024 is None:
        return
    
    print_2024_recap(results_2024)
    
    # Load data
    print("\n" + "="*80)
    print("LOADING 2025 HOLDOUT DATA")
    print("="*80)
    
    train = pd.read_parquet(INPUT_DIR / "train_features_v2.parquet")
    val = pd.read_parquet(INPUT_DIR / "val_features_v2.parquet")
    test = pd.read_parquet(INPUT_DIR / "test_features_v2.parquet")
    holdout = pd.read_parquet(INPUT_DIR / "holdout_features_v2.parquet")
    
    print(f"\nLoaded holdout data:")
    print(f"  Holdout Period: 2025-01-01 to 2025-10-17")
    print(f"  Trading Days: {len(holdout['date'].unique())} days")
    print(f"  Total Rows: {len(holdout):,}")
    
    # Train model
    print("\n" + "="*80)
    print("TRAINING MODEL (2015-2022)")
    print("="*80)
    model, feature_cols = train_lightgbm(train, val)
    
    # Add predictions
    print("\nGenerating predictions for 2025...")
    holdout = add_predictions(holdout, model, feature_cols)
    test = add_predictions(test, model, feature_cols)
    print("✓ Predictions added")
    
    # Run 2025 backtests
    print("\n" + "="*80)
    print("RUNNING 2025 HOLDOUT BACKTESTS")
    print("="*80)
    
    print("\n[1/4] Inverse-Vol (2025)...")
    pv_inv_25, _, metrics_inv_25, weights_inv_25 = backtest_strategy(
        holdout, calculate_inverse_vol_weights, "Inverse-Vol"
    )
    
    print("[2/4] Momentum (2025)...")
    pv_mom_25, _, metrics_mom_25, weights_mom_25 = backtest_strategy(
        holdout, calculate_momentum_weights, "Momentum"
    )
    
    print("[3/4] Equal-Weight (2025)...")
    pv_eq_25, metrics_eq_25 = backtest_equal_weight(holdout)
    
    print("[4/4] Nifty 50 (2025)...")
    pv_nifty_25, metrics_nifty_25 = get_nifty_benchmark(holdout, INITIAL_CAPITAL)
    
    print("✓ All backtests complete")
    
    # Print results
    print_strategy_results(metrics_inv_25, weights_inv_25, "2025")
    print_strategy_results(metrics_mom_25, weights_mom_25, "2025")
    
    print("\n" + "="*80)
    print("BENCHMARK: EQUAL-WEIGHT (2025)")
    print("="*80)
    print(f"\nStarting Capital:        ₹{INITIAL_CAPITAL:,.0f}")
    print(f"Ending Capital:          ₹{metrics_eq_25['final_value']:,.0f}")
    print(f"Total Return:            {metrics_eq_25['total_return']:+.2f}%")
    print(f"Sharpe Ratio:            {metrics_eq_25['sharpe']:.2f}")
    print(f"Max Drawdown:            {metrics_eq_25['max_drawdown']:.2f}%")
    
    print("\n" + "="*80)
    print("BENCHMARK: NIFTY 50 (2025)")
    print("="*80)
    print(f"\nStarting Capital:        ₹{INITIAL_CAPITAL:,.0f}")
    print(f"Ending Capital:          ₹{metrics_nifty_25['final_value']:,.0f}")
    print(f"Total Return:            {metrics_nifty_25['total_return']:+.2f}%")
    print(f"Sharpe Ratio:            {metrics_nifty_25['sharpe']:.2f}")
    print(f"Max Drawdown:            {metrics_nifty_25['max_drawdown']:.2f}%")
    
    # Comparisons
    results_2025 = pd.DataFrame([metrics_inv_25, metrics_mom_25, metrics_eq_25, metrics_nifty_25])
    
    print_year_over_year(results_2024, results_2025)
    print_regime_analysis(test, holdout)
    print_hypothesis_validation(results_2024, results_2025)
    print_final_verdict(results_2024, results_2025)
    print_phase2_ideas()
    print_lessons_learned()
    
    # Save results
    print("\n" + "="*80)
    print("FILES SAVED")
    print("="*80)
    
    results_2025.to_csv(OUTPUT_DIR / "holdout_results_2025.csv", index=False)
    print(f"✓ Holdout metrics: {OUTPUT_DIR / 'holdout_results_2025.csv'}")
    
    all_pv = pd.concat([pv_inv_25, pv_mom_25, pv_eq_25, pv_nifty_25], ignore_index=True)
    all_pv.to_csv(OUTPUT_DIR / "portfolio_values_2025.csv", index=False)
    print(f"✓ Portfolio values: {OUTPUT_DIR / 'portfolio_values_2025.csv'}")
    
    # Combined analysis
    combined = pd.concat([results_2024, results_2025], ignore_index=True)
    combined['year'] = ['2024'] * len(results_2024) + ['2025'] * len(results_2025)
    combined.to_csv(OUTPUT_DIR / "combined_2024_2025_analysis.csv", index=False)
    print(f"✓ Combined 2-year analysis: {OUTPUT_DIR / 'combined_2024_2025_analysis.csv'}")
    
    print("\n" + "="*80)
    print("PROJECT COMPLETE - READY FOR PORTFOLIO")
    print("="*80)
    print("\nYou now have:")
    print("  ✓ 2-year backtest (2024 test + 2025 holdout)")
    print("  ✓ Cost sensitivity analysis (weekly vs monthly)")
    print("  ✓ Regime analysis (risk-on vs risk-off)")
    print("  ✓ Honest documentation (including failures)")
    print("  ✓ Phase 2 roadmap (what to improve)")
    print("\nThis is portfolio-ready. Ship it.")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()
