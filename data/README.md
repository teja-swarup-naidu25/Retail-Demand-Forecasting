# M5 source data

Download source archive: https://zenodo.org/records/12636070
DOI: 10.5281/zenodo.12636070

The source archive is downloaded by `python scripts/download_m5.py`. It extracts the calendar, weekly prices and one of the sales files into this folder:

- `data/raw/calendar.csv`
- `data/raw/sell_prices.csv`
- `data/raw/sales_train_evaluation.csv` (preferred) or `data/raw/sales_train_validation.csv`

The script verifies the published archive MD5. The original data source is connected to the M5 Forecasting Accuracy competition; consult the dataset record and competition terms for applicable reuse rights. Do not upload raw files to a public Git repository without verifying permission.
