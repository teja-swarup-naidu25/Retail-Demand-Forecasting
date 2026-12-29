"""Translate demand forecasts and validation errors into reorder recommendations."""
from __future__ import annotations
import math
import numpy as np
import pandas as pd
from scipy.stats import norm


def service_z(service_level: float) -> float:
    if not 0.50 < service_level < 1.0:
        raise ValueError("Service level must be between 0.50 and 1.00 (exclusive).")
    return float(norm.ppf(service_level))


def build_inventory_table(forecasts: pd.DataFrame, validation_scored: pd.DataFrame,
                          lead_time_days=7, service_level=0.95):
    if lead_time_days < 1:
        raise ValueError("Lead time must be at least one day.")
    z = service_z(service_level)
    # Validation residual RMSE provides a transparent uncertainty proxy per item.
    residuals = validation_scored.assign(error=lambda x: x.sales - x.forecast)
    error_sigma = residuals.groupby("item_id").error.apply(
        lambda x: float(np.sqrt(np.mean(np.square(x))))
    ).to_dict()
    rows = []
    for item, grp in forecasts.groupby("item_id"):
        grp = grp.sort_values("d_num")
        next_days = grp.head(lead_time_days).forecast.astype(float).to_numpy()
        mean_daily = float(np.mean(next_days)) if len(next_days) else 0.0
        sigma = float(error_sigma.get(item, 0.0))
        safety = z * sigma * math.sqrt(lead_time_days)
        lead_demand = float(next_days.sum())
        reorder_point = lead_demand + safety
        rows.append({
            "item_id": item,
            "forecast_next_7d_units": float(grp.head(7).forecast.sum()),
            "forecast_next_28d_units": float(grp.forecast.sum()),
            "lead_time_days": int(lead_time_days),
            "service_level": float(service_level),
            "mean_daily_demand_during_lead_time": mean_daily,
            "validation_daily_error_rmse": sigma,
            "safety_stock_units": float(safety),
            "lead_time_demand_units": lead_demand,
            "reorder_point_units": float(reorder_point),
            "current_stock_units": np.nan,
            "recommended_order_units": np.nan,
        })
    return pd.DataFrame(rows).sort_values("forecast_next_28d_units", ascending=False)


def recommend_order(reorder_point: float, on_hand: float, on_order: float = 0.0) -> int:
    if min(on_hand, on_order) < 0:
        raise ValueError("On-hand and on-order stock cannot be negative.")
    return max(0, int(math.ceil(reorder_point - on_hand - on_order)))
