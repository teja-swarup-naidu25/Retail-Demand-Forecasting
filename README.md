# Retail Demand Forecasting & Inventory Optimisation

**Project 4 · Classical ML · Multi-step time-series forecasting · Inventory planning**

An end-to-end project that forecasts daily unit demand for retail products and translates the forecasts into simple replenishment recommendations. It uses the public M5 Forecasting Accuracy / Walmart retail dataset, with a laptop-sized sample (one store and the top 80 products selected using pre-validation sales only).

## Business problem

Retailers need to estimate what each product will sell over the next 28 days. Under-forecasting can cause stockouts; over-forecasting can increase holding and waste costs. This project compares statistical baselines and classical machine-learning models, then calculates reorder points under explicit lead-time and service-level assumptions.

## Dataset

The M5 dataset contains daily Walmart product sales, product/store hierarchy, a calendar of dates and events, SNAP indicators, and weekly sell prices. The original competition forecasts unit sales over 28-day horizons. See the [Kaggle competition page](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) and [Zenodo dataset record](https://zenodo.org/records/12636070).

The dataset is not included in this repository or the source ZIP. Download the compressed dataset to `data/raw/` using the provided script. The script accepts either the evaluation sales file (1,941 observed days) or the validation sales file (1,913 observed days) and chooses a chronological holdout accordingly. Check the source record's current licence and reuse terms before redistribution or commercial use.

## Project scope and validation

- Default store: `CA_1`.
- Default sample: 80 products, ranked by sales before the validation window. Change this with `--top-items`.
- Feature history: sales lags (1, 7, 14, 28 and 56 days), rolling averages/volatility, daily calendar fields, event flags, SNAP and price features.
- Methods: seasonal-naive (7-day), moving-average (28-day), Ridge Regression, Random Forest and HistGradientBoosting.
- Forecasting: recursively forecast one day at a time across the 28-day horizon; generated forecasts are fed back as lags for later days.
- Validation: model selection uses a 28-day validation horizon. With the evaluation file this is d_1886–d_1913; with the validation file it uses the final 28 days before d_1914 (d_1858–d_1885).
- Test: the next untouched 28-day window. The evaluation file uses d_1914–d_1941; the validation file uses d_1886–d_1913.
- Metrics: MAE, RMSE, WAPE, sMAPE and mean per-item RMSSE. WAPE is the model-selection metric.

## Inventory logic

`Reorder point = forecast demand during lead time + safety stock`

`Safety stock = z(service level) × validation forecast error RMSE × sqrt(lead time days)`

The user enters on-hand stock, stock already on order, lead time and target service level. The recommended order is the non-negative ceiling of reorder point minus available inventory. M5 does not contain actual on-hand stock, supplier lead-time distributions, holding costs, lost-sales costs or order costs, so these are planning scenarios—not claims of measured savings.

## Setup (Windows PowerShell)

From the project root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/download_m5.py
python run_project.py
python -m streamlit run dashboard/app.py
```

Run unit tests:

```powershell
python -m unittest discover -s tests -v
```

Run with a smaller/larger item sample or another store:

```powershell
python run_project.py --store CA_1 --top-items 40
```

## Repository structure

- `src/`: data loader, features, models, recursive forecasting, evaluation, inventory calculations and plots.
- `scripts/download_m5.py`: downloads the source archive and checks its MD5 before extracting the CSV files.
- `notebooks/`: five guided notebooks covering EDA, features, backtesting and inventory recommendations.
- `dashboard/app.py`: Streamlit forecasting and inventory-planning dashboard.
- `docs/`: methodology, model card, results interpretation and deployment notes.
- `tests/`: unit tests for leakage-aware features, metrics and inventory logic.

## Important limitations

- This is a selected-product sample from one store, not a full 42,840-series hierarchical M5 forecast.
- A chronological holdout is used; random train/test splitting would leak future time patterns.
- Recursive forecasts can accumulate errors over the 28-day horizon.
- Top-item selection is based only on pre-validation sales.
- Inventory rules require real business inputs before operational use.
- Historical Walmart demand patterns may not transport to another retailer, country or time period.

## Attribution

Dataset: M5 Forecasting Accuracy / Walmart retail sales, Kaggle competition and Zenodo record DOI `10.5281/zenodo.12636070`. Research reference: Makridakis, Spiliotis & Assimakopoulos (2022), *M5 accuracy competition: Results, findings, and conclusions*, International Journal of Forecasting, 38(4), 1346–1364. https://doi.org/10.1016/j.ijforecast.2021.10.009.

The MIT licence in this repository applies to project code, not automatically to the third-party dataset.
