# Methodology

## 1. Scope

The project forecasts daily item-level unit sales for a single Walmart store (default `CA_1`). A default of 80 products is selected by historical unit sales ending before the validation window. This produces enough product-level variation to demonstrate global forecasting without requiring a workstation-scale full M5 run.

## 2. Chronological validation

When `sales_train_evaluation.csv` is available, training ends at d_1885, validation is d_1886–d_1913, and the final test period is d_1914–d_1941. If the source archive only includes `sales_train_validation.csv` (d_1–d_1913), validation is d_1858–d_1885 and the final test is d_1886–d_1913. Dates are mapped through the M5 calendar file.

The validation window chooses the forecasting method by WAPE. Test metrics are reported once after model selection. Forecasts are recursive: the first forecasted day uses observed lags, and each predicted day is appended to the series before the next day is forecast. This avoids using actual future sales as lag features during a 28-day forecast.

## 3. Feature engineering

All predictors are available as of the forecast date: sales lags (1, 7, 14, 28, 56), rolling means and rolling standard deviation calculated from sales strictly before the target date, item/dept/category labels, weekday, month, year, weekend indicator, special-event types, SNAP flag and sell price. The target is next-day unit sales. `sales.shift(1)` is used before rolling calculations; same-day target sales are not used in the features.

## 4. Candidate models

- Seasonal Naive: repeat the value from seven days earlier, recursively.
- Moving Average: repeat the mean of the previous 28 days, recursively.
- Ridge Regression: one global pooled model with one-hot product and calendar categories.
- Random Forest Regressor: non-linear pooled model with one-hot categories.
- HistGradientBoosting Regressor: gradient-boosted tree model with one-hot categories.

## 5. Metrics

MAE and RMSE are unit-based errors. WAPE is total absolute error divided by total actual units across the forecast sample. sMAPE is the symmetric percentage error. Mean per-item RMSSE scales each product's RMSE by its in-sample seven-day seasonal-naive error. Lower is better for all these reported error measures. WAPE is used for validation model selection.

The project does not claim a full official M5 WRMSSE score because the full hierarchy and official evaluation weights are not implemented in this focused one-store sample.

## 6. Inventory translation

The reorder point is forecast demand across the assumed supplier lead time plus safety stock. Safety stock uses the normal quantile for the desired service level and the per-item validation forecast RMSE scaled by the square root of lead time. Order quantity is calculated only after a user enters on-hand and on-order stock.

This is an illustrative single-period policy. Actual inventory systems should incorporate lead-time uncertainty, minimum order quantities, pack sizes, holding cost, stockout cost, perishability, substitutions and order calendars.

## 7. Risks and limitations

- One store and a limited set of high-volume products are used.
- Product-level forecast uncertainty is approximated by validation residual RMSE.
- Forecast errors can compound during recursive multi-day prediction.
- Inventory cost data and live stock data are absent from M5.
- Historical data may not represent present-day demand or another retailer.
