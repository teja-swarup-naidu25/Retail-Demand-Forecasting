from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.config import FIGURE_DIR, REPORT_DIR


def create_plots(frame, metrics, forecasts, validation_metrics=None):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    daily = frame.groupby("date", as_index=False).sales.sum()
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(daily.date, daily.sales, linewidth=0.9)
    ax.set_title("Daily unit sales — selected store and product sample")
    ax.set_xlabel("Date"); ax.set_ylabel("Units sold")
    fig.tight_layout(); fig.savefig(FIGURE_DIR / "01_total_sales_over_time.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    rank = frame.groupby("item_id").sales.sum().sort_values(ascending=False).head(15)
    rank.sort_values().plot(kind="barh", ax=ax)
    ax.set_title("Top products by historical units sold")
    ax.set_xlabel("Units sold")
    fig.tight_layout(); fig.savefig(FIGURE_DIR / "02_top_products.png", dpi=160); plt.close(fig)

    if not metrics.empty:
        compare = metrics.sort_values("wape")
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh(compare.model, compare.wape)
        ax.set_title("Model comparison — validation WAPE")
        ax.set_xlabel("Weighted absolute percentage error (lower is better)")
        fig.tight_layout(); fig.savefig(FIGURE_DIR / "03_model_comparison_wape.png", dpi=160); plt.close(fig)

    if not forecasts.empty:
        winner = metrics.sort_values("wape").iloc[0].model
        product = forecasts.loc[forecasts.model == winner, "item_id"].iloc[0]
        sub = forecasts[(forecasts.model == winner) & (forecasts.item_id == product)]
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(sub.date, sub.sales, marker="o", label="Actual")
        ax.plot(sub.date, sub.forecast, marker="o", label="Forecast")
        ax.set_title(f"Validation forecast example — {product}")
        ax.set_ylabel("Units"); ax.legend()
        fig.tight_layout(); fig.savefig(FIGURE_DIR / "04_validation_forecast_example.png", dpi=160); plt.close(fig)
