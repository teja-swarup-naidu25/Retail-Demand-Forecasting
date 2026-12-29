"""Interactive demand forecasting and inventory planning dashboard."""
from pathlib import Path
import json
import math
import pandas as pd
import plotly.express as px
import streamlit as st
from src.config import ROOT, REPORT_DIR, PROCESSED_DIR
from src.inventory import recommend_order, service_z

st.set_page_config(page_title="Retail Demand & Inventory Planner", page_icon="📦", layout="wide")
st.title("📦 Retail Demand Forecasting & Inventory Planner")
st.caption("M5 Walmart retail sales · 28-day recursive forecasts · reorder-point scenarios")

summary_path = REPORT_DIR / "project_summary.json"
forecast_path = REPORT_DIR / "test_forecasts.csv"
metrics_path = REPORT_DIR / "test_metrics.csv"
validation_metrics_path = REPORT_DIR / "validation_metrics.csv"
inventory_path = REPORT_DIR / "inventory_recommendations.csv"
data_path = PROCESSED_DIR / "m5_store_sample.csv"
missing = [p.name for p in [summary_path, forecast_path, metrics_path, validation_metrics_path, inventory_path, data_path] if not p.exists()]
if missing:
    st.error("Project outputs are not available yet. Run `python scripts/download_m5.py` and then `python run_project.py` from the project root.")
    st.write("Missing:", missing)
    st.stop()

summary = json.loads(summary_path.read_text(encoding="utf-8"))
forecast = pd.read_csv(forecast_path, parse_dates=["date"])
metrics = pd.read_csv(metrics_path)
validation_metrics = pd.read_csv(validation_metrics_path)
inventory = pd.read_csv(inventory_path)
actuals = pd.read_csv(data_path, parse_dates=["date"])

winner = summary["selected_model_by_validation_wape"]
store = summary["store"]
validation_winner = validation_metrics.sort_values("wape").iloc[0]
selected = forecast.loc[forecast.model == winner].copy()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Store", store)
c2.metric("Products analysed", f"{summary['sample']['selected_items']:,}")
c3.metric("Forecast horizon", "28 days")
c4.metric("Selected model", winner)

st.info(f"Model selected using validation WAPE: **{winner}**. The test window is held out from model selection.")

st.subheader("Forecast quality — test period")
st.dataframe(metrics.sort_values("wape"), use_container_width=True, hide_index=True)
metric_fig = px.bar(metrics.sort_values("wape"), x="model", y="wape", title="Test WAPE by forecasting method", labels={"wape":"WAPE (lower is better)", "model":"Method"})
st.plotly_chart(metric_fig, use_container_width=True)

st.subheader("Product-level forecast")
products = sorted(selected.item_id.astype(str).unique())
product = st.selectbox("Select product", products)
test_start_day = int(summary["test_window"]["forecast_days"][0])
product_history = actuals.loc[(actuals.item_id.astype(str) == product) & (actuals.d_num < test_start_day)].sort_values("d_num").tail(84)
product_test_actual = actuals.loc[(actuals.item_id.astype(str) == product) & (actuals.d_num >= test_start_day)].sort_values("d_num")
product_forecast = selected.loc[selected.item_id.astype(str) == product].sort_values("d_num")
chart = pd.concat([
    product_history[["date", "sales"]].assign(series="Historical demand"),
    product_test_actual[["date", "sales"]].assign(series="Actual test demand"),
    product_forecast[["date", "forecast"]].rename(columns={"forecast":"sales"}).assign(series="Model forecast"),
], ignore_index=True)
st.plotly_chart(px.line(chart, x="date", y="sales", color="series", markers=True, title=f"28-day forecast vs actual demand — {product}", labels={"sales":"Units", "date":"Date"}), use_container_width=True)

st.subheader("Inventory recommendation calculator")
rec = inventory.loc[inventory.item_id.astype(str) == product].iloc[0]
col1, col2, col3 = st.columns(3)
with col1:
    on_hand = st.number_input("Current on-hand units", min_value=0, value=20, step=1)
with col2:
    on_order = st.number_input("Units already on order", min_value=0, value=0, step=1)
with col3:
    lead_time = st.slider("Supplier lead time (days)", min_value=1, max_value=28, value=7)
service_level = st.select_slider("Target service level", options=[0.90,0.95,0.975,0.99], value=0.95)

# Recompute recommendation for the user's lead-time/service-level inputs.
forecast_by_day = product_forecast.sort_values("d_num").forecast.astype(float).tolist()
lead_demand = float(sum(forecast_by_day[:lead_time]))
sigma_daily = float(rec.validation_daily_error_rmse)
safety_stock = service_z(service_level) * sigma_daily * math.sqrt(lead_time)
reorder_point = lead_demand + safety_stock
order_qty = recommend_order(reorder_point, on_hand, on_order)
a,b,c,d = st.columns(4)
a.metric("Lead-time demand", f"{lead_demand:.1f} units")
b.metric("Safety stock", f"{safety_stock:.1f} units")
c.metric("Reorder point", f"{reorder_point:.1f} units")
d.metric("Suggested order", f"{order_qty} units")
st.caption("Scenario assumptions: the lead time and service level are user inputs. The uncertainty proxy is this product's validation forecast RMSE. M5 does not provide current stock, replenishment delays, holding costs or lost-sales costs.")

st.subheader("Top products by forecast demand")
top = inventory.sort_values("forecast_next_28d_units", ascending=False).head(15)
st.plotly_chart(px.bar(top.sort_values("forecast_next_28d_units"), x="forecast_next_28d_units", y="item_id", orientation="h", title="Products with highest predicted 28-day demand", labels={"forecast_next_28d_units":"Forecast units", "item_id":"Product"}), use_container_width=True)

with st.expander("Methodology and limitations"):
    st.markdown("""
    - Dataset: M5 Forecasting Accuracy, Walmart daily unit sales.
    - Scope: one store and top products selected using pre-validation sales only.
    - Validation: train through d_1885 and recursively forecast d_1886–d_1913.
    - Final test: train through d_1913 and recursively forecast d_1914–d_1941.
    - Methods: seasonal-naive and moving-average baselines, Ridge Regression, Random Forest and HistGradientBoosting.
    - Features: sales lags, rolling means and volatility, calendar events, SNAP indicator and item price.
    - Inventory: reorder point = demand during assumed lead time + safety stock based on validation forecast error.
    - This is a decision-support prototype, not a production inventory system. Supplier lead times, stockout costs, holding costs and real on-hand inventory must be supplied by an operator.
    """)
st.caption("See README.md, docs/METHODOLOGY.md and docs/EXPERIMENT_CARD.md for details.")
