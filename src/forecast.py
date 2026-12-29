"""Rolling-origin recursive evaluation and multi-day forecasts."""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.config import FEATURES
from src.features import add_historical_features, make_recursive_features
from src.models import build_model, MODEL_NAMES, recursive_baseline


def make_history_maps(frame, cutoff_day):
    hist = frame.loc[frame.d_num <= cutoff_day].sort_values(["item_id", "d_num"])
    history = {str(item): grp.sales.astype(float).tolist() for item, grp in hist.groupby("item_id", sort=False)}
    meta = {}
    for item, grp in hist.groupby("item_id", sort=False):
        r = grp.iloc[-1]
        meta[str(item)] = {
            "item_id": str(item), "dept_id": str(r.dept_id), "cat_id": str(r.cat_id),
            "last_price": float(r.sell_price)
        }
    return history, meta


def make_calendar_price_maps(frame, calendar, start_day, end_day):
    cal = calendar.copy()
    cal = cal.set_index("d_num", drop=False)
    price_rows = frame[["item_id", "d_num", "sell_price"]].drop_duplicates(["item_id", "d_num"])
    price_map = {(str(r.item_id), int(r.d_num)): float(r.sell_price) for r in price_rows.itertuples()}
    return cal, price_map


def recursive_model_forecast(model, frame, calendar, start_day, end_day, model_name):
    history, meta = make_history_maps(frame, start_day - 1)
    calendar_map, price_map = make_calendar_price_maps(frame, calendar, start_day, end_day)
    rows = []
    for day in range(start_day, end_day + 1):
        X = make_recursive_features(history, meta, calendar_map, price_map, day)
        # Index order is the same as the item's history mapping.
        predictions = np.maximum(0.0, model.predict(X[FEATURES]))
        day_records = []
        for item_id, pred in zip(X.index.astype(str), predictions):
            value = float(pred)
            history[item_id].append(value)
            day_records.append({"item_id": item_id, "d_num": day, "forecast": value, "model": model_name})
        rows.extend(day_records)
    return pd.DataFrame(rows)


def recursive_baseline_frame(frame, start_day, end_day, method):
    history, _ = make_history_maps(frame, start_day - 1)
    return pd.DataFrame(recursive_baseline(history, start_day, end_day, method))


def evaluate_forecasts(frame, forecasts, start_day, end_day):
    actual = frame.loc[frame.d_num.between(start_day, end_day), ["item_id", "d_num", "sales"]]
    merged = forecasts.merge(actual, on=["item_id", "d_num"], how="inner", validate="one_to_one")
    if merged.empty:
        raise ValueError("Forecasts did not match actual sales. Check day numbers and item selection.")
    err = merged.sales.to_numpy(dtype=float) - merged.forecast.to_numpy(dtype=float)
    abs_err = np.abs(err)
    denominator = float(merged.sales.abs().sum())
    wape = float(abs_err.sum() / denominator) if denominator > 0 else float("nan")
    smape_den = np.abs(merged.sales.to_numpy()) + np.abs(merged.forecast.to_numpy())
    smape = float(np.mean(np.where(smape_den > 0, 2 * abs_err / smape_den, 0)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(abs_err))
    # RMSSE: scale each item by its in-sample one-step seasonal-naive MSE, then average.
    scales = []
    for item, grp in frame.loc[frame.d_num < start_day].sort_values("d_num").groupby("item_id"):
        y = grp.sales.to_numpy(dtype=float)
        if len(y) > 7:
            scale = float(np.mean((y[7:] - y[:-7]) ** 2))
            if scale > 0:
                sub = merged.loc[merged.item_id == item]
                if len(sub):
                    scales.append(float(np.mean((sub.sales - sub.forecast) ** 2) / scale) ** 0.5)
    rmsse = float(np.mean(scales)) if scales else float("nan")
    return {"mae": mae, "rmse": rmse, "wape": wape, "smape": smape, "mean_item_rmsse": rmsse,
            "rows": int(len(merged)), "actual_units": float(merged.sales.sum()),
            "forecast_units": float(merged.forecast.sum())}, merged


def train_and_forecast_all(frame, calendar, train_end, forecast_start, forecast_end):
    train_features = add_historical_features(frame, train_end)
    if train_features.empty:
        raise ValueError("No training rows after feature engineering. Check data and lag window.")
    comparison = []
    all_forecasts = []
    # Simple recursive baselines
    for method in ["Seasonal Naive (7-day)", "Moving Average (28-day)"]:
        f = recursive_baseline_frame(frame, forecast_start, forecast_end, method)
        metrics, scored = evaluate_forecasts(frame, f, forecast_start, forecast_end)
        comparison.append({"model": method, **metrics})
        all_forecasts.append(scored.assign(model=method))
    # Classical ML candidates
    for name in MODEL_NAMES:
        model = build_model(name)
        model.fit(train_features[FEATURES], train_features["sales"].astype(float))
        f = recursive_model_forecast(model, frame, calendar, forecast_start, forecast_end, name)
        metrics, scored = evaluate_forecasts(frame, f, forecast_start, forecast_end)
        comparison.append({"model": name, **metrics})
        all_forecasts.append(scored.assign(model=name))
    return pd.DataFrame(comparison), pd.concat(all_forecasts, ignore_index=True)
