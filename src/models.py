"""Classical ML forecasting models and recursive baselines."""
from __future__ import annotations
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from src.config import NUMERIC_FEATURES, CATEGORICAL_FEATURES, FEATURES, RANDOM_STATE


def build_model(name: str):
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    if name == "Random Forest":
        categorical = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=5)),
        ])
        pre = ColumnTransformer([
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ])
        estimator = RandomForestRegressor(
            n_estimators=120, max_depth=18, min_samples_leaf=3,
            max_features=0.9, n_jobs=-1, random_state=RANDOM_STATE
        )
    elif name == "HistGradientBoosting":
        categorical = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=False)),
        ])
        pre = ColumnTransformer([
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ])
        estimator = HistGradientBoostingRegressor(
            max_iter=180, learning_rate=0.07, max_leaf_nodes=31,
            l2_regularization=1.0, random_state=RANDOM_STATE
        )
    elif name == "Ridge Regression":
        categorical = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=5)),
        ])
        pre = ColumnTransformer([
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ])
        estimator = Ridge(alpha=10.0)
    else:
        raise ValueError(f"Unknown model: {name}")
    return Pipeline([("preprocessor", pre), ("model", estimator)])


MODEL_NAMES = ["Ridge Regression", "Random Forest", "HistGradientBoosting"]


def recursive_baseline(history_by_item, start_day, end_day, method="Seasonal Naive (7-day)"):
    history = {k: list(map(float, v)) for k, v in history_by_item.items()}
    records = []
    for day in range(start_day, end_day + 1):
        day_values = {}
        for item, vals in history.items():
            if method == "Seasonal Naive (7-day)":
                pred = vals[-7]
            elif method == "Moving Average (28-day)":
                pred = float(np.mean(vals[-28:]))
            else:
                raise ValueError(f"Unknown baseline: {method}")
            pred = max(0.0, float(pred))
            day_values[item] = pred
            records.append({"item_id": item, "d_num": day, "forecast": pred, "model": method})
        for item, pred in day_values.items():
            history[item].append(pred)
    return records
