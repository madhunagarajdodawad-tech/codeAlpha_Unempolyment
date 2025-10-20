#!/usr/bin/env python3
"""
ad_sales_analysis_fixed.py
-----------------------------------
Analyze how changes in advertising (TV, radio, online) impact sales.

Usage:
    python ad_sales_analysis_fixed.py                # uses synthetic example data
    python ad_sales_analysis_fixed.py --input file.csv   # uses your own CSV

Your CSV must have columns:
    date (YYYY-MM-DD), tv_k, radio_k, online_k, sales_k
"""

import argparse
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import os
import sys

np.random.seed(42)

# ---------------------------------------------------------------------
# 1. Synthetic data generator
# ---------------------------------------------------------------------
def make_synthetic(n_weeks=200, start_date="2021-01-01"):
    start = datetime.fromisoformat(start_date)
    dates = [start + timedelta(weeks=i) for i in range(n_weeks)]

    tv = np.clip(np.random.normal(50, 10, n_weeks) + 5*np.sin(np.linspace(0, 6*np.pi, n_weeks)), 5, None)
    radio = np.clip(np.random.normal(20, 6, n_weeks) + 3*np.cos(np.linspace(0, 4*np.pi, n_weeks)), 1, None)
    online = np.clip(np.random.normal(40, 12, n_weeks) + 10*np.sin(np.linspace(0, 3*np.pi, n_weeks)), 2, None)

    season = 10 * np.sin(2 * np.pi * np.arange(n_weeks) / 52)
    trend = 0.2 * np.arange(n_weeks) / n_weeks * 100

    def lagged_sum(x, weights):
        return np.convolve(x, weights, mode='full')[:len(x)]

    weights_tv = np.array([0.6, 0.25, 0.1, 0.05])
    weights_radio = np.array([0.7, 0.2, 0.1])
    weights_online = np.array([0.5, 0.3, 0.15, 0.05])

    tv_eff = lagged_sum(tv, weights_tv)
    radio_eff = lagged_sum(radio, weights_radio)
    online_eff = lagged_sum(online, weights_online)

    base = 200
    sales = (base
             + 1.8 * tv_eff
             + 2.2 * radio_eff
             + 3.5 * online_eff
             + season
             + trend
             + np.random.normal(0, 10, n_weeks))

    df = pd.DataFrame({
        'date': dates,
        'tv_k': tv,
        'radio_k': radio,
        'online_k': online,
        'sales_k': sales
    })
    return df

# ---------------------------------------------------------------------
# 2. Helper functions
# ---------------------------------------------------------------------
def add_lags(df, channels, max_lag=3):
    df = df.copy()
    for ch in channels:
        for lag in range(1, max_lag+1):
            df[f'{ch}_lag{lag}'] = df[ch].shift(lag)
    df = df.dropna().reset_index(drop=True)
    return df

def fit_models(df, channels, lag_cols):
    X_base = sm.add_constant(df[channels])
    y = df['sales_k']
    model_base = sm.OLS(y, X_base).fit()

    X_lag = sm.add_constant(df[channels + lag_cols])
    model_lag = sm.OLS(y, X_lag).fit()

    return model_base, model_lag

def compute_elasticities(model_base, df, channels):
    means = df[channels + ['sales_k']].mean()
    elasticities = {}
    for ch in channels:
        coef = model_base.params.get(ch, 0.0)
        elasticities[ch] = (coef * means[ch]) / means['sales_k']
    return elasticities

def scenario_simulation(model_lag, df, channels, lag_cols, online_increase_pct=0.20):
    df_scenario = df.copy()
    if 'online_k' in channels:
        df_scenario['online_k'] = df_scenario['online_k'] * (1.0 + online_increase_pct)

    X_scenario = sm.add_constant(df_scenario[channels + lag_cols])
    X_orig = sm.add_constant(df[channels + lag_cols])

    pred_scenario = model_lag.predict(X_scenario)
    pred_orig = model_lag.predict(X_orig)

    avg_change = pred_scenario.mean() - pred_orig.mean()
    pct_change = avg_change / pred_orig.mean() * 100
    return avg_change, pct_change, pred_orig, pred_scenario

def save_model_summaries(model_base, model_lag, out_dir="/tmp"):
    os.makedirs(out_dir, exist_ok=True)
    base_path = os.path.join(out_dir, "model_base_summary.txt")
    lag_path = os.path.join(out_dir, "model_lag_summary.txt")
    with open(base_path, 'w') as f:
        f.write(model_base.summary().as_text())
    with open(lag_path, 'w') as f:
        f.write(model_lag.summary().as_text())
    return base_path, lag_path

def quick_plots(df, pred_index=None, preds=None, contribs=None):
    if preds is not None and pred_index is not None:
        plt.figure(figsize=(10,4))
        plt.plot(df.loc[pred_index, 'date'], df.loc[pred_index, 'sales_k'], label='actual')
        plt.plot(df.loc[pred_index, 'date'], preds, label='predicted', linestyle='--')
        plt.xlabel('date'); plt.ylabel('sales_k')
        plt.title('Actual vs Predicted Sales (Holdout)')
        plt.legend(); plt.tight_layout()
        plt.savefig('actual_vs_predicted.png')
        print("Saved: actual_vs_predicted.png")

    if contribs is not None:
        plt.figure(figsize=(10,4))
        for name, series in contribs.items():
            plt.plot(df['date'], series, label=name)
        plt.xlabel('date'); plt.ylabel('contribution (k units)')
        plt.title('Approx Contemporaneous Channel Contributions')
        plt.legend(); plt.tight_layout()
        plt.savefig('channel_contributions.png')
        print("Saved: channel_contributions.png")

# ---------------------------------------------------------------------
# 3. Main analysis
# ---------------------------------------------------------------------
def main(args):
    # Load or generate data
    if args.input:
        print(f"Loading input file: {args.input}")
        df = pd.read_csv(args.input, parse_dates=['date'])
        required = {'date','tv_k','radio_k','online_k','sales_k'}
        if not required.issubset(set(df.columns)):
            print("ERROR: CSV must contain: date, tv_k, radio_k, online_k, sales_k")
            sys.exit(1)
    else:
        print("No input provided — generating synthetic dataset.")
        df = make_synthetic()

    channels = ['tv_k','radio_k','online_k']
    df = df.sort_values('date').reset_index(drop=True)
    df_lag = add_lags(df, channels, max_lag=3)
    lag_cols = [c for c in df_lag.columns if 'lag' in c]

    model_base, model_lag = fit_models(df_lag, channels, lag_cols)
    elasticities = compute_elasticities(model_base, df_lag, channels)

    # Train/test split (80/20 time split)
    X = sm.add_constant(df_lag[channels + lag_cols])
    y = df_lag['sales_k']
    split = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    model_lag_train = sm.OLS(y_train, X_train).fit()
    preds = model_lag_train.predict(X_test)

    # --- FIXED RMSE for all sklearn versions ---
    import numpy as np
    try:
        from sklearn.metrics import root_mean_squared_error
        rmse = root_mean_squared_error(y_test, preds)
    except ImportError:
        rmse = np.sqrt(mean_squared_error(y_test, preds))
    # -------------------------------------------

    r2 = r2_score(y_test, preds)

    # Scenario simulation
    avg_change, pct_change, pred_orig, pred_scenario = scenario_simulation(
        model_lag, df_lag, channels, lag_cols, args.scenario_pct
    )

    print("\n--- Baseline (contemporaneous) coefficients ---")
    print(model_base.params)
    print("\n--- Elasticities at sample mean (approx) ---")
    for k,v in elasticities.items():
        print(f"  {k}: {v:.4f}")
    print(f"\nHoldout performance (lag model): RMSE={rmse:.3f}, R²={r2:.3f}")
    print(f"\nScenario: +{int(args.scenario_pct*100)}% online spend")
    print(f"→ Avg predicted sales change = {avg_change:.3f} (k units), Δ% = {pct_change:.2f}%")

    base_path, lag_path = save_model_summaries(model_base, model_lag, out_dir=args.output_dir)
    print(f"\nSaved model summaries to:\n  {base_path}\n  {lag_path}")

    contribs = {
        'tv_contrib': model_base.params.get('tv_k',0) * df_lag['tv_k'],
        'radio_contrib': model_base.params.get('radio_k',0) * df_lag['radio_k'],
        'online_contrib': model_base.params.get('online_k',0) * df_lag['online_k']
    }

    quick_plots(df_lag, pred_index=X_test.index, preds=preds, contribs=contribs)

# ---------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Advertising impact on sales analysis")
    parser.add_argument("--input", "-i", type=str, default=None, help="CSV file with columns date,tv_k,radio_k,online_k,sales_k")
    parser.add_argument("--scenario-pct", "-s", type=float, default=0.20, help="Increase % for online spend scenario (default 0.20 = 20%)")
    parser.add_argument("--output-dir", "-o", type=str, default="/tmp", help="Directory to save model summaries")
    args = parser.parse_args()
    main(args)
