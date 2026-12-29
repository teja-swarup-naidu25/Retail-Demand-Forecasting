# Project build plan

1. Data loading and quality review for M5 sales, calendar and weekly price sources.
2. EDA of store/product sales, zero-demand share, calendar effects and price levels.
3. Leakage-aware lag and rolling feature engineering.
4. Baseline comparison (seasonal naive and moving average).
5. Classical ML forecasting (Ridge, Random Forest, HistGradientBoosting).
6. Recursive 28-day forecast evaluation using chronological validation and test periods.
7. Product-level reorder point and safety stock scenarios.
8. Streamlit dashboard, documentation and tests.

The project is deliberately scoped to one store and a top-item subset first. Expanding to all 10 stores or adding hierarchical reconciliation is a future extension, not a requirement for the first deliverable.
