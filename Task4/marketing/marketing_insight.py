#!/usr/bin/env python3
"""
marketing_insights.py

Usage:
    python marketing_insights.py                          # runs on synthetic data
    python marketing_insights.py --input data.csv --price 12.5

CSV expected columns if using real data:
    date (YYYY-MM-DD)  OPTIONAL but recommended
    tv_k               (ad spend in thousands of currency units)
    radio_k
    online_k
    sales_k            (sales in units; if in thousands, set --units-thousands flag)

Outputs:
    - prints a summary of actionable insights to console
    - saves "marketing_insights_report.csv" with metrics
    - saves two PNG plots (contributions and actual vs predicted)
"""

import os
import argparse
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import statsmodels.api as sm
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

np.random.seed(42)

# --------------------------
# Utilities / Data creation
# --------------------------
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
    df = pd.DataFrame({'date': dates, 'tv_k': tv, 'radio_k': radio, 'online_k': online, 'sales_k': sales})
    return df

def load_or_create(path):
    if path:
        if os.path.exists(path):
            print(f"Loading data from: {path}")
            df = pd.read_csv(path, parse_dates=['date'] if 'date' in pd.read_csv(path, nrows=0).columns else None)
            return df
        else:
            print(f"Warning: file not found at {path}. Generating synthetic data.")
    else:
        print("No input file provided — generating synthetic data.")
    return make_synthetic()

# --------------------------
# Feature engineering
# --------------------------
def add_lags(df, channels, max_lag=3):
    df = df.copy()
    for ch in channels:
        for lag in range(1, max_lag+1):
            df[f'{ch}_lag{lag}'] = df[ch].shift(lag)
    df = df.dropna().reset_index(drop=True)
    return df

# --------------------------
# Modeling & metrics
# --------------------------
def fit_models(df, channels, lag_cols):
    # baseline contemporaneous
    X_base = sm.add_constant(df[channels])
    y = df['sales_k']
    model_base = sm.OLS(y, X_base).fit()

    # lag model
    X_lag = sm.add_constant(df[channels + lag_cols])
    model_lag = sm.OLS(y, X_lag).fit()
    return model_base, model_lag

def compute_elasticities(model, df, channels):
    means = df[channels + ['sales_k']].mean()
    elasticities = {}
    for ch in channels:
        coef = model.params.get(ch, 0.0)
        # elasticity = (coef * mean_spend) / mean_sales  (coef units: units per $k)
        elasticities[ch] = (coef * means[ch]) / means['sales_k']
    return elasticities

def compute_marginal_return(model, channels):
    # returns units per additional $1 (not per $k) for clarity, and per $k matched later
    marg_per_k = {}
    for ch in channels:
        coef = model.params.get(ch, 0.0)  # units per $k
        marg_per_k[ch] = coef  # units per $k spend
    return marg_per_k

def compute_roi(marginal_units_per_k, price_per_unit):
    # For each $1k spent, revenue = marginal_units_per_k * price_per_unit
    roi_per_k = {}
    for ch, units_per_k in marginal_units_per_k.items():
        revenue_per_k = units_per_k * price_per_unit
        # cost per k is 1000 currency units, so ROI per $1k = revenue_per_k / 1000
        roi_per_k[ch] = {'revenue_per_k': revenue_per_k, 'roi_per_k': revenue_per_k / 1000.0}
    return roi_per_k

# --------------------------
# Recommendation engine
# --------------------------
def recommend_reallocation(current_spend, marginal_roi):
    """
    Simple heuristic: move budget away from channels with roi_per_k below median to those above median,
    in proportion to the difference. This is a conservative reallocation suggestion.
    current_spend: dict channel->current spend (k)
    marginal_roi: dict channel->{'roi_per_k': ...}
    returns recommended_spend dict channel->new spend (k)
    """
    channels = list(current_spend.keys())
    rois = np.array([marginal_roi[ch]['roi_per_k'] for ch in channels])
    median = np.median(rois)

    # channels to reduce (below median) and increase (above median)
    reduce = [ch for ch in channels if marginal_roi[ch]['roi_per_k'] < median]
    increase = [ch for ch in channels if marginal_roi[ch]['roi_per_k'] > median]

    total_reduce_amount = 0.0
    recommended = current_spend.copy()

    # reduce up to 10% of each low-performing channel (conservative)
    for ch in reduce:
        amount = current_spend[ch] * 0.10  # 10% of current spend
        recommended[ch] -= amount
        total_reduce_amount += amount

    if increase and total_reduce_amount > 0:
        # allocate proportionally by (roi - median)
        weights = np.array([marginal_roi[ch]['roi_per_k'] - median for ch in increase])
        weights = np.maximum(weights, 0.0)
        if weights.sum() == 0:
            # equal split
            for ch in increase:
                recommended[ch] += total_reduce_amount / len(increase)
        else:
            for i, ch in enumerate(increase):
                recommended[ch] += total_reduce_amount * (weights[i] / weights.sum())

    return recommended, reduce, increase

# --------------------------
# Scenario simulation
# --------------------------
def simulate_online_increase(df, model_lag, channels, lag_cols, pct_increase=0.20):
    df_scenario = df.copy()
    df_scenario['online_k'] = df_scenario['online_k'] * (1.0 + pct_increase)
    X_scenario = sm.add_constant(df_scenario[channels + lag_cols])
    X_orig = sm.add_constant(df[channels + lag_cols])
    pred_scenario = model_lag.predict(X_scenario)
    pred_orig = model_lag.predict(X_orig)
    avg_change = pred_scenario.mean() - pred_orig.mean()
    pct_change = avg_change / pred_orig.mean() * 100
    return avg_change, pct_change

# --------------------------
# Reporting & plots
# --------------------------
def save_report(report_df, out_path='marketing_insights_report.csv'):
    report_df.to_csv(out_path, index=False)
    print(f"Saved report to {out_path}")

def plot_contributions(df, coef_base, channels, out_file='channel_contributions.png'):
    plt.figure(figsize=(10,4))
    for ch in channels:
        plt.plot(df['date'], coef_base.get(ch,0) * df[ch], label=f'{ch}_contrib')
    plt.xlabel('date'); plt.ylabel('contribution (units)')
    plt.title('Approx Contemporaneous Channel Contributions')
    plt.legend(); plt.tight_layout()
    plt.savefig(out_file)
    print(f"Saved contributions plot to {out_file}")

def plot_actual_vs_pred(df, y_true, y_pred, out_file='actual_vs_predicted.png'):
    plt.figure(figsize=(10,4))
    plt.plot(df['date'], y_true, label='actual')
    plt.plot(df['date'], y_pred, label='predicted', linestyle='--')
    plt.xlabel('date'); plt.ylabel('sales_k')
    plt.title('Actual vs Predicted Sales')
    plt.legend(); plt.tight_layout()
    plt.savefig(out_file)
    print(f"Saved actual vs predicted plot to {out_file}")

# --------------------------
# Main workflow
# --------------------------
def main(args):
    df = load_or_create(args.input)
    # rename or ensure standard columns
    # Accept some common name variations
    df_cols = {c.lower(): c for c in df.columns}
    colmap = {}
    for want in ['date','tv_k','radio_k','online_k','sales_k','sales']:
        if want in df_cols:
            colmap[df_cols[want]] = want
    # If sales_k missing but Sales exists, map accordingly
    if 'sales_k' not in df.columns and 'Sales' in df.columns:
        df = df.rename(columns={'Sales':'sales_k'})

    # If legacy Advertising.csv style column names (TV, Radio, Newspaper, Sales), try mapping
    if 'tv_k' not in df.columns and 'TV' in df.columns:
        df = df.rename(columns={'TV':'tv_k'})
    if 'radio_k' not in df.columns and 'Radio' in df.columns:
        df = df.rename(columns={'Radio':'radio_k'})
    if 'online_k' not in df.columns and 'Online' in df.columns:
        df = df.rename(columns={'Online':'online_k'})
    if 'sales_k' not in df.columns and 'Sales' in df.columns:
        df = df.rename(columns={'Sales':'sales_k'})

    # If still missing, try to infer first numeric columns
    needed = ['tv_k','radio_k','online_k','sales_k']
    if not all([c in df.columns for c in needed]):
        # pick first 4 numeric columns as fallback
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) >= 4:
            df = df.rename(columns={
                numeric_cols[0]: 'tv_k',
                numeric_cols[1]: 'radio_k',
                numeric_cols[2]: 'online_k',
                numeric_cols[3]: 'sales_k'
            })
            print("Auto-mapped first numeric columns to tv_k, radio_k, online_k, sales_k")
        else:
            raise ValueError("Input data doesn't contain required columns and could not auto-map. Provide a CSV with tv_k, radio_k, online_k, sales_k.")

    # If date missing, create a simple index-based date for plotting
    if 'date' not in df.columns:
        df = df.reset_index().rename(columns={'index':'date'})
        df['date'] = pd.to_datetime(df['date'], unit='D', origin=pd.Timestamp('2021-01-01'))

    # If sales are in thousands flag, user can set --units-thousands but default assume units
    if args.units_thousands:
        df['sales_k'] = df['sales_k'] * 1000.0

    channels = ['tv_k','radio_k','online_k']
    df = df.sort_values('date').reset_index(drop=True)

    # create lag features
    df_lag = add_lags(df, channels, max_lag=3)
    lag_cols = [c for c in df_lag.columns if 'lag' in c]

    # Fit models
    model_base, model_lag = fit_models(df_lag, channels, lag_cols)

    # Predict with lag model
    X_lag = sm.add_constant(df_lag[channels + lag_cols])
    y = df_lag['sales_k']
    # simple holdout evaluation (last 20%)
    split = int(len(X_lag) * 0.8)
    X_train, X_test = X_lag.iloc[:split], X_lag.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    model_lag_train = sm.OLS(y_train, X_train).fit()
    preds = model_lag_train.predict(X_test)
    try:
        from sklearn.metrics import root_mean_squared_error
        rmse = root_mean_squared_error(y_test, preds)
    except ImportError:
        rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    # Elasticities and marginal returns
    elasticities = compute_elasticities(model_base, df_lag, channels)
    marginal_per_k = compute_marginal_return(model_base, channels)  # units per $k
    roi = compute_roi(marginal_per_k, args.price_per_unit)

    # Current average spend per channel (k)
    avg_spend = {ch: df_lag[ch].mean() for ch in channels}

    # Recommend reallocation
    recommended_spend, reduced_channels, increased_channels = recommend_reallocation(avg_spend, roi)

    # Simulate online increase scenario
    avg_change, pct_change = simulate_online_increase(df_lag, model_lag, channels, lag_cols, args.scenario_online)

    # Reporting
    print("\n=== ACTIONABLE INSIGHTS ===")
    print(f"Model holdout performance: RMSE={rmse:.2f}, R^2={r2:.2f}\n")

    print("Channel marginal contribution (units per $1k spend):")
    for ch in channels:
        print(f"  {ch}: {marginal_per_k[ch]:.3f} units per $1k")

    print("\nElasticities (approx at sample means):")
    for ch, val in elasticities.items():
        print(f"  {ch}: {val:.3f}")

    print("\nEstimated ROI per $1k spend (revenue per $1k and ROI ratio):")
    for ch, v in roi.items():
        print(f"  {ch}: revenue_per_k = {v['revenue_per_k']:.2f}, roi_per_k = {v['roi_per_k']:.4f} (revenue / 1000)")

    print("\nAverage weekly spend by channel (k units):")
    for ch, s in avg_spend.items():
        print(f"  {ch}: {s:.2f}k")

    print("\nRecommended conservative reallocation (reduce low-ROI channels by 10% each, reassign to higher-ROI ones):")
    for ch in channels:
        print(f"  {ch}: current {avg_spend[ch]:.2f}k -> recommended {recommended_spend[ch]:.2f}k")
    if reduced_channels:
        print(f"  Channels reduced: {reduced_channels}")
    if increased_channels:
        print(f"  Channels increased: {increased_channels}")

    print(f"\nScenario: increase online spend by {int(args.scenario_online*100)}% -> avg predicted sales change = {avg_change:.2f} units, percent change = {pct_change:.2f}%")

    # Save report dataframe
    report = []
    for ch in channels:
        report.append({
            'channel': ch,
            'marginal_units_per_k': marginal_per_k[ch],
            'elasticity': elasticities[ch],
            'revenue_per_k': roi[ch]['revenue_per_k'],
            'roi_per_k': roi[ch]['roi_per_k'],
            'avg_spend_k': avg_spend[ch],
            'recommended_spend_k': recommended_spend[ch]
        })
    report_df = pd.DataFrame(report)
    save_report(report_df, out_path=args.output_csv)

    # Plots
    try:
        coef_base = model_base.params.to_dict()
        plot_contributions(df_lag, coef_base, channels, out_file='channel_contributions.png')
        # predicted series from full lag_model
        pred_full = model_lag.predict(sm.add_constant(df_lag[channels + lag_cols]))
        plot_actual_vs_pred(df_lag, df_lag['sales_k'], pred_full, out_file='actual_vs_predicted.png')
    except Exception as e:
        print(f"Warning: plotting failed: {e}")

# --------------------------
# CLI
# --------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate actionable marketing insights from ad spend and sales data.")
    parser.add_argument("--input", "-i", type=str, default=None, help="Path to CSV with columns date,tv_k,radio_k,online_k,sales_k")
    parser.add_argument("--price", "--price-per-unit", dest="price_per_unit", type=float, default=1.0,
                        help="Price (revenue) per unit sold (used to compute ROI). Default=1.0")
    parser.add_argument("--units-thousands", action='store_true',
                        help="If sales_k column is in thousands and you want to convert to units, set this flag.")
    parser.add_argument("--scenario-online", type=float, default=0.20,
                        help="Scenario percent increase in online spend for simulation (default 0.20 = 20%)")
    parser.add_argument("--output-csv", type=str, default="marketing_insights_report.csv",
                        help="Filename for summary CSV report")
    args = parser.parse_args()
    main(args)
