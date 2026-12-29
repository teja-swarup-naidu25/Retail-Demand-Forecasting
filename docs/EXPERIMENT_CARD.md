# Forecasting experiment card

## Dataset

M5 Forecasting Accuracy: daily sales by item and store, product hierarchy, calendar events, SNAP indicators and weekly prices. Default store `CA_1`.

## Sample selection

Top 80 products by unit sales through the final pre-validation day. No validation/test outcomes are used for product selection. Set a different number with `--top-items`.

## Prediction target

Daily unit sales for each selected product. Forecast horizon: 28 days.

## Split

Chronological: 28-day validation and next 28-day final test. Exact day indices depend on which sales file was provided, and are recorded in `outputs/reports/project_summary.json`.

## Models

Seasonal Naive (7-day), Moving Average (28-day), Ridge Regression, Random Forest and HistGradientBoosting.

## Selection and metrics

Select on validation WAPE. Report MAE, RMSE, WAPE, sMAPE and mean per-item RMSSE on validation and test. Do not choose a model based on final test metrics.

## Intended use

Educational decision support for retail demand forecasting and inventory planning. Not a production procurement decision system.

## Known limitations

Single store, selected products, historical demand, recursive error propagation, no live inventory position, uncertain lead times and no holding/lost-sales cost data.
