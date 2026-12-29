"""Leakage-aware lag, rolling, calendar and price feature engineering."""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.config import FIRST_LAG_DAY, NUMERIC_FEATURES, CATEGORICAL_FEATURES, FEATURES


def add_historical_features(frame: pd.DataFrame, max_day: int) -> pd.DataFrame:
    """Create one-step-ahead supervised rows using only information before target day."""
    df = frame.loc[frame.d_num <= max_day].copy()
    df = df.sort_values(["item_id", "d_num"]).reset_index(drop=True)
    grouped_sales = df.groupby("item_id", observed=True)["sales"]
    for lag in [1, 7, 14, 28, 56]:
        df[f"lag_{lag}"] = grouped_sales.shift(lag)
    shifted = grouped_sales.shift(1)
    for window in [7, 14, 28, 56]:
        df[f"rolling_mean_{window}"] = shifted.groupby(df["item_id"]).transform(
            lambda s: s.rolling(window=window, min_periods=window).mean()
        )
    df["rolling_std_28"] = shifted.groupby(df["item_id"]).transform(
        lambda s: s.rolling(window=28, min_periods=28).std()
    )
    price_lag = df.groupby("item_id", observed=True)["sell_price"].shift(7)
    df["price_change_7"] = np.where(
        price_lag > 0, df["sell_price"] / price_lag - 1.0, 0.0
    )
    df["price"] = df["sell_price"]
    df["day_of_month"] = pd.to_datetime(df["date"]).dt.day
    state = df["state_id"].astype(str)
    snap_ca = df["snap_CA"].fillna(0) if "snap_CA" in df else 0
    snap_tx = df["snap_TX"].fillna(0) if "snap_TX" in df else 0
    snap_wi = df["snap_WI"].fillna(0) if "snap_WI" in df else 0
    df["snap"] = np.select(
        [state.eq("CA"), state.eq("TX"), state.eq("WI")],
        [snap_ca, snap_tx, snap_wi], default=0
    ).astype("int8")
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].fillna("Unknown").astype(str)
    df = df.dropna(subset=[f"lag_{x}" for x in [1, 7, 14, 28, 56]] + ["rolling_mean_56", "rolling_std_28"])
    return df


def _future_row(history, meta, cal_row, price, price_7_days_ago=None):
    h = np.asarray(history, dtype=float)
    if len(h) < 56:
        raise ValueError("At least 56 days of history are required for forecasting features.")
    past_price = float(price_7_days_ago if price_7_days_ago is not None else meta.get("last_price", price))
    return {
        "lag_1": h[-1], "lag_7": h[-7], "lag_14": h[-14],
        "lag_28": h[-28], "lag_56": h[-56],
        "rolling_mean_7": float(np.mean(h[-7:])),
        "rolling_mean_14": float(np.mean(h[-14:])),
        "rolling_mean_28": float(np.mean(h[-28:])),
        "rolling_mean_56": float(np.mean(h[-56:])),
        "rolling_std_28": float(np.std(h[-28:], ddof=1)),
        "price": float(price),
        "price_change_7": float(price / past_price - 1.0) if past_price > 0 else 0.0,
        "day_of_month": int(pd.Timestamp(cal_row["date"]).day),
        "month": int(cal_row["month"]), "year": int(cal_row["year"]),
        "wday": int(cal_row["wday"]), "is_weekend": int(cal_row["is_weekend"]),
        "snap": int(cal_row.get("snap_CA", 0)), "event_flag": int(cal_row["event_flag"]),
        "item_id": str(meta["item_id"]), "dept_id": str(meta["dept_id"]),
        "cat_id": str(meta["cat_id"]), "weekday": str(cal_row["weekday"]),
        "event_type_1": str(cal_row["event_type_1"]),
        "event_type_2": str(cal_row["event_type_2"]),
    }


def make_recursive_features(history_by_item, meta_by_item, calendar_by_day, price_by_item_day, day_number):
    cal_row = calendar_by_day.loc[day_number]
    rows = []
    for item_id, history in history_by_item.items():
        meta = meta_by_item[item_id]
        price = price_by_item_day.get((item_id, day_number), meta.get("last_price", 0.0))
        price_7 = price_by_item_day.get((item_id, day_number - 7), meta.get("last_price", price))
        rows.append(_future_row(history, meta, cal_row, price, price_7))
    return pd.DataFrame(rows, index=list(history_by_item.keys()))


def feature_columns():
    return list(NUMERIC_FEATURES), list(CATEGORICAL_FEATURES), list(FEATURES)
