"""Load the M5 sales, calendar and price tables and create a laptop-sized sample."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from src.config import (
    SALES_EVALUATION_FILE, SALES_VALIDATION_FILE, CALENDAR_FILE, PRICES_FILE, STORE_ID, TOP_N_ITEMS,
    PROCESSED_DIR, REPORT_DIR
)

ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]


def _require_files():
    sales_file = SALES_EVALUATION_FILE if SALES_EVALUATION_FILE.exists() else SALES_VALIDATION_FILE
    missing = [str(p) for p in (sales_file, CALENDAR_FILE, PRICES_FILE) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "M5 raw data files are missing:\n- " + "\n- ".join(missing)
            + "\nRun: python scripts/download_m5.py"
        )
    return sales_file


def load_m5_sample(store_id=STORE_ID, top_n=TOP_N_ITEMS):
    sales_file = _require_files()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    calendar = pd.read_csv(CALENDAR_FILE)
    calendar["date"] = pd.to_datetime(calendar["date"], errors="coerce")
    calendar["d_num"] = calendar["d"].str.replace("d_", "", regex=False).astype(int)
    for col in ["event_name_1", "event_type_1", "event_name_2", "event_type_2"]:
        if col not in calendar:
            calendar[col] = "Unknown"
        calendar[col] = calendar[col].fillna("None").astype(str)
    calendar["weekday"] = calendar["weekday"].fillna("Unknown").astype(str)
    calendar["event_flag"] = (
        calendar["event_type_1"].ne("None") | calendar["event_type_2"].ne("None")
    ).astype("int8")
    calendar["is_weekend"] = calendar["weekday"].isin(["Saturday", "Sunday"]).astype("int8")

    sales_header = pd.read_csv(sales_file, nrows=0).columns.tolist()
    day_cols = [c for c in sales_header if c.startswith("d_") and c[2:].isdigit()]
    day_cols = sorted(day_cols, key=lambda x: int(x[2:]))
    day_count = len(day_cols)
    # Use the official 28-day validation period when evaluation sales are present.
    # The Zenodo archive may expose only the validation file; use the final 28 days as test.
    if day_count >= 1941:
        validation_start, validation_end, test_start, test_end = 1886, 1913, 1914, 1941
    elif day_count >= 1913:
        validation_start, validation_end, test_start, test_end = 1858, 1885, 1886, 1913
    else:
        raise ValueError(f"Expected at least 1,913 daily sales columns; found {day_count}.")
    usecols = ID_COLS + day_cols
    sales = pd.read_csv(sales_file, usecols=usecols)
    sales = sales.loc[sales.store_id == store_id].copy()
    if sales.empty:
        raise ValueError(f"Store {store_id} was not found in the M5 sales file.")
    history_cols = [f"d_{i}" for i in range(1, validation_start)]
    sales["historical_units"] = sales[history_cols].sum(axis=1)
    selected = (
        sales.sort_values("historical_units", ascending=False)
        .head(top_n)[ID_COLS]
    )
    sales = sales.merge(selected, on=ID_COLS, how="inner")
    sales_wide = sales[ID_COLS + day_cols].copy()
    sales_long = sales_wide.melt(
        id_vars=ID_COLS, value_vars=day_cols,
        var_name="d", value_name="sales"
    )
    sales_long["d_num"] = sales_long["d"].str.replace("d_", "", regex=False).astype("int16")
    sales_long["sales"] = pd.to_numeric(sales_long["sales"], errors="coerce").fillna(0).astype("float32")

    calendar_cols = [
        "d", "d_num", "date", "wm_yr_wk", "weekday", "wday", "month", "year",
        "event_name_1", "event_type_1", "event_name_2", "event_type_2",
        "snap_CA", "snap_TX", "snap_WI", "event_flag", "is_weekend"
    ]
    frame = sales_long.merge(calendar[calendar_cols], on=["d", "d_num"], how="left", validate="many_to_one")

    prices = pd.read_csv(PRICES_FILE, dtype={"store_id": str, "item_id": str})
    prices = prices.loc[prices.store_id == store_id].copy()
    prices["sell_price"] = pd.to_numeric(prices["sell_price"], errors="coerce")
    frame = frame.merge(
        prices[["store_id", "item_id", "wm_yr_wk", "sell_price"]],
        on=["store_id", "item_id", "wm_yr_wk"], how="left", validate="many_to_one"
    )
    frame = frame.sort_values(["item_id", "d_num"]).reset_index(drop=True)
    frame["sell_price"] = frame.groupby("item_id", observed=True)["sell_price"].ffill()
    frame["sell_price"] = frame.groupby("item_id", observed=True)["sell_price"].bfill()
    frame["sell_price"] = frame["sell_price"].fillna(frame["sell_price"].median()).fillna(0)
    frame["date"] = pd.to_datetime(frame["date"])
    frame.to_csv(PROCESSED_DIR / "m5_store_sample.csv", index=False)

    quality = {
        "store_id": store_id,
        "selected_items": int(frame.item_id.nunique()),
        "rows": int(len(frame)),
        "first_date": str(frame.date.min().date()),
        "last_date": str(frame.date.max().date()),
        "sales_days_per_item": int(frame.groupby("item_id").size().median()),
        "selected_by": f"Top {top_n} items ranked by unit sales through d_{validation_start - 1}; validation and test days excluded from selection.",
        "dataset_days": int(day_count),
        "validation_start": int(validation_start), "validation_end": int(validation_end),
        "test_start": int(test_start), "test_end": int(test_end),
        "train_end": int(validation_start - 1),
        "missing_sales_filled_with_zero": True,
        "price_missing_after_forward_backward_fill": int(frame.sell_price.isna().sum()),
    }
    (REPORT_DIR / "data_quality.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    return frame, calendar, quality
