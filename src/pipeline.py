"""End-to-end M5 subset pipeline with a validation window and untouched test window."""
from __future__ import annotations
import json
import joblib
import pandas as pd
from src.config import (
    PROCESSED_DIR, MODEL_DIR, REPORT_DIR, FIGURE_DIR,
    STORE_ID, TOP_N_ITEMS, FEATURES
)
from src.data import load_m5_sample
from src.features import add_historical_features
from src.models import build_model, MODEL_NAMES
from src.forecast import recursive_model_forecast, recursive_baseline_frame, evaluate_forecasts
from src.inventory import build_inventory_table
from src.plots import create_plots


def _run_window(frame, calendar, train_end, start_day, end_day, save_models=False):
    train_features = add_historical_features(frame, train_end)
    if train_features.empty:
        raise ValueError("Not enough historical data to build lag features.")
    records, forecast_frames, models = [], [], {}
    for name in ["Seasonal Naive (7-day)", "Moving Average (28-day)"]:
        forecast = recursive_baseline_frame(frame, start_day, end_day, name)
        metrics, scored = evaluate_forecasts(frame, forecast, start_day, end_day)
        records.append({"model": name, **metrics})
        forecast_frames.append(scored.assign(model=name))
    for name in MODEL_NAMES:
        print(f"Training {name} through d_{train_end}...", flush=True)
        model = build_model(name)
        model.fit(train_features[FEATURES], train_features.sales.astype(float))
        forecast = recursive_model_forecast(model, frame, calendar, start_day, end_day, name)
        metrics, scored = evaluate_forecasts(frame, forecast, start_day, end_day)
        records.append({"model": name, **metrics})
        forecast_frames.append(scored.assign(model=name))
        models[name] = model
    return pd.DataFrame(records), pd.concat(forecast_frames, ignore_index=True), models


def run_pipeline(store_id=STORE_ID, top_n=TOP_N_ITEMS):
    for path in [PROCESSED_DIR, MODEL_DIR, REPORT_DIR, FIGURE_DIR]:
        path.mkdir(parents=True, exist_ok=True)
    print("[1/5] Loading M5 files and selecting a laptop-sized store/item sample", flush=True)
    frame, calendar, quality = load_m5_sample(store_id=store_id, top_n=top_n)

    print(f"[2/5] Validation: train through d_{quality['validation_start'] - 1}, forecast d_{quality['validation_start']}–d_{quality['validation_end']}", flush=True)
    validation_start = quality["validation_start"]
    validation_end = quality["validation_end"]
    test_start = quality["test_start"]
    test_end = quality["test_end"]
    validation_metrics, validation_forecasts, validation_models = _run_window(
        frame, calendar, validation_start - 1, validation_start, validation_end
    )
    validation_metrics.to_csv(REPORT_DIR / "validation_metrics.csv", index=False)
    validation_forecasts = validation_forecasts.merge(
        frame[["item_id", "d_num", "date"]], on=["item_id", "d_num"], how="left"
    )
    validation_forecasts.to_csv(REPORT_DIR / "validation_forecasts.csv", index=False)
    winner = validation_metrics.sort_values("wape").iloc[0].model
    (MODEL_DIR / "selected_model.json").write_text(json.dumps({"selected_on_validation_wape": winner}, indent=2), encoding="utf-8")

    print(f"[3/5] Test: refit candidates through d_{validation_end}; evaluate d_{test_start}–d_{test_end}", flush=True)
    # Evaluate all candidates on the test window for diagnostic transparency,
    # but the winner was already selected only from validation metrics.
    test_metrics, test_forecasts, test_models = _run_window(
        frame, calendar, validation_end, test_start, test_end
    )
    test_metrics.to_csv(REPORT_DIR / "test_metrics.csv", index=False)
    test_forecasts = test_forecasts.merge(
        frame[["item_id", "d_num", "date", "dept_id", "cat_id"]],
        on=["item_id", "d_num"], how="left"
    )
    test_forecasts.to_csv(REPORT_DIR / "test_forecasts.csv", index=False)
    if winner in test_models:
        joblib.dump(test_models[winner], MODEL_DIR / "selected_forecaster.joblib", compress=3)

    print("[4/5] Inventory recommendations from selected-model test forecasts", flush=True)
    winner_validation = validation_forecasts.loc[validation_forecasts.model == winner].copy()
    winner_test = test_forecasts.loc[test_forecasts.model == winner].copy()
    inventory = build_inventory_table(winner_test, winner_validation, lead_time_days=7, service_level=0.95)
    inventory.to_csv(REPORT_DIR / "inventory_recommendations.csv", index=False)

    print("[5/5] Creating project charts and summary", flush=True)
    create_plots(frame, validation_metrics, validation_forecasts)
    summary = {
        "project": "Retail Demand Forecasting and Inventory Optimisation",
        "dataset": "M5 Forecasting Accuracy / Walmart retail sales",
        "store": store_id,
        "sample": quality,
        "validation_window": {"train_through_day": validation_start - 1, "forecast_days": [validation_start, validation_end]},
        "test_window": {"train_through_day": validation_end, "forecast_days": [test_start, test_end]},
        "selected_model_by_validation_wape": winner,
        "validation_metrics": validation_metrics.to_dict(orient="records"),
        "test_metrics": test_metrics.to_dict(orient="records"),
        "inventory_assumptions": {"lead_time_days": 7, "service_level": 0.95, "uncertainty_proxy": "Per-item RMSE of validation forecast residuals"},
        "limitations": [
            "This is a top-item sample from one store, not the full M5 hierarchy.",
            "The selection of items is based only on sales before the validation period.",
            "Inventory on-hand, supplier lead-time distribution, order costs, holding costs and lost-sales costs are not in the M5 data.",
            "Reorder points are scenario recommendations based on assumed lead time and service level, not observed operational savings.",
            "Recursive multi-day forecasts can accumulate error; interpret forecasts as decision support, not certainty."
        ]
    }
    (REPORT_DIR / "project_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_pipeline()
    print(json.dumps({"selected_model": result["selected_model_by_validation_wape"], "validation_metrics": result["validation_metrics"], "test_metrics": result["test_metrics"]}, indent=2))
