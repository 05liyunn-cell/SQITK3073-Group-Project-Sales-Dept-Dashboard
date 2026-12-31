
# 1. IMPORT LIBRARIES AND SETTINGS

from pathlib import Path
from itertools import product
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "03_Data_Cleaning"))
from database import load_table_to_df, overwrite_table_safely 

OUTPUT = HERE / "04_Sales_Forecasting" / "Sales_Forecasting_Output"

HORIZON = 16
SEASON = 7
LEAD_TIME = 2
Z = 1.65

# 2. LOAD AND PREPARE SALES DATA

def seasonal_naive(y, horizon):
    
    return np.resize(y[-SEASON:], horizon)

def weekday_average(y, horizon):
    recent = y[-28:]
    weekly = recent[-(len(recent) // SEASON * SEASON):]
    average = weekly.reshape(-1, SEASON).mean(axis=0)
    return np.resize(average, horizon)


def smooth(y, alpha, beta, gamma, phi=0.9):
    
    level = y[:SEASON].mean()
    trend = 0.0
    season = list(y[:SEASON] - level)
    sse = 0.0
    for t in range(SEASON, len(y)):
        s = season[t - SEASON]
        sse += (y[t] - (level + phi * trend + s)) ** 2
        new_level = alpha * (y[t] - s) + (1 - alpha) * (level + phi * trend)
        trend = beta * (new_level - level) + (1 - beta) * phi * trend
        season.append(gamma * (y[t] - new_level) + (1 - gamma) * s)
        level = new_level
    return sse, level, trend, season[-SEASON:]


def holt_winters(y, horizon, phi=0.9):
    grid = product([0.05, 0.1, 0.2, 0.4], [0.01, 0.1], [0.05, 0.1, 0.3])
    best = min(grid, key=lambda p: smooth(y, *p)[0])
    _, level, trend, season = smooth(y, *best)
    damp = np.cumsum(phi ** np.arange(1, horizon + 1))
    return np.clip(level + damp * trend + np.resize(season, horizon), 0, None)


MODELS = {"Seasonal Naive": seasonal_naive, "Weekday Average": weekday_average,
          "Holt-Winters": holt_winters}


def wape(actual, pred):
    """Total absolute error as % of total actual sales (safe with zeros)."""
    return np.abs(actual - pred).sum() / max(actual.sum(), 1) * 100


def forecast_sales(wide):
    
    forecasts, metrics = [], []
    future = pd.date_range(wide.index[-1] + pd.Timedelta(days=1), periods=HORIZON)
    for family in wide.columns:
        y = wide[family].to_numpy(dtype=float)
        train, valid = y[:-2 * HORIZON], y[-2 * HORIZON:-HORIZON]
        best = min(MODELS, key=lambda m: wape(valid, MODELS[m](train, HORIZON)))
        actual = y[-HORIZON:]
        pred = MODELS[best](y[:-HORIZON], HORIZON)
        base = seasonal_naive(y[:-HORIZON], HORIZON)
        metrics.append({
            "family": family, "model": best,
            "rmse": np.sqrt(np.mean((actual - pred) ** 2)),
            "wape_pct": wape(actual, pred),
            "baseline_wape_pct": wape(actual, base),
            "abs_error": np.abs(actual - pred).sum(),
            "base_error": np.abs(actual - base).sum(),
            "actual_total": actual.sum(),
        })
        
        margin = 1.28 * np.sqrt(np.mean((actual - pred) ** 2))
        next_sales = MODELS[best](y, HORIZON)
        forecasts.append(pd.DataFrame({
            "forecast_date": future.strftime("%Y-%m-%d"), "family": family,
            "predicted_sales": next_sales.round(2),
            "lower_ci": np.clip(next_sales - margin, 0, None).round(2),
            "upper_ci": (next_sales + margin).round(2), "model_name": best}))
    return pd.concat(forecasts, ignore_index=True), pd.DataFrame(metrics)


def stockout_alerts():
   
    inv = load_table_to_df("inventory_clean")
    inv["date"] = pd.to_datetime(inv["date"])
    inv = inv.sort_values("date")
    keys = ["store_id", "product_id"]
    recent = inv.groupby(keys).tail(28)
    out = recent.groupby(keys)["units_sold"].agg(daily_demand="mean", demand_std="std")
    last = inv.groupby(keys).tail(1).set_index(keys)
    out["stock_on_hand"] = (last["inventory_level"] - last["units_sold"]).clip(lower=0)
    out["reorder_point"] = (out["daily_demand"] * LEAD_TIME
                            + Z * out["demand_std"] * np.sqrt(LEAD_TIME))
    out["days_of_cover"] = out["stock_on_hand"] / out["daily_demand"].clip(lower=1)
    out["stockout_date"] = last["date"] + pd.to_timedelta(
        np.floor(out["days_of_cover"]) + 1, unit="D")
    out["status"] = np.select(
        [out["days_of_cover"] < 1, out["stock_on_hand"] < out["reorder_point"]],
        ["CRITICAL", "REORDER"], default="OK")
    shortfall = out["reorder_point"] + out["daily_demand"] * 7 - out["stock_on_hand"]
    out["suggested_order"] = np.where(out["status"] == "OK", 0, np.ceil(shortfall))
    numbers = out.select_dtypes("number").columns
    out[numbers] = out[numbers].round(2)
    return out.reset_index().sort_values("days_of_cover")

def load_sales():
    df = load_table_to_df("store_sales_daily")

    df["date"] = pd.to_datetime(df["date"])

    wide = df.pivot_table(
        index="date",
        columns="family",
        values="total_sales",
        aggfunc="sum"
    ).asfreq("D")

    wide = wide.fillna(0)
    return wide.tail(730)

def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    forecasts, metrics = forecast_sales(load_sales())
    alerts = stockout_alerts()

    total = metrics["actual_total"].sum()
    print(f"\nModel WAPE:    {metrics['abs_error'].sum() / total * 100:.2f}%")
    print(f"Baseline WAPE: {metrics['base_error'].sum() / total * 100:.2f}%")
    print(metrics["model"].value_counts().to_string())
    top = metrics.nlargest(5, "actual_total")
    print(top[["family", "model", "rmse", "wape_pct", "baseline_wape_pct"]]
          .round(2).to_string(index=False))
    print("\nStock status:\n" + alerts["status"].value_counts().to_string())

    forecasts.to_csv(OUTPUT / "demand_forecasts.csv", index=False)
    metrics.drop(columns=["abs_error", "base_error"]).round(2).to_csv(
        OUTPUT / "forecast_metrics.csv", index=False)
    alerts.to_csv(OUTPUT / "stockout_alerts.csv", index=False)

    overwrite_table_safely(forecasts, "demand_forecasts")
    print("Saved to SQLite table demand_forecasts")

if __name__ == "__main__":
    main()