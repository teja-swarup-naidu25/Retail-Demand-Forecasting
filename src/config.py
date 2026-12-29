from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
REPORT_DIR = OUTPUT_DIR / "reports"

SALES_EVALUATION_FILE = RAW_DIR / "sales_train_evaluation.csv"
SALES_VALIDATION_FILE = RAW_DIR / "sales_train_validation.csv"
SALES_FILE = SALES_EVALUATION_FILE
CALENDAR_FILE = RAW_DIR / "calendar.csv"
PRICES_FILE = RAW_DIR / "sell_prices.csv"

STORE_ID = "CA_1"
TOP_N_ITEMS = 80
RANDOM_STATE = 42
FIRST_LAG_DAY = 57
VALIDATION_START = 1886
VALIDATION_END = 1913
TEST_START = 1914
TEST_END = 1941
FORECAST_HORIZON = 28

NUMERIC_FEATURES = [
    "lag_1", "lag_7", "lag_14", "lag_28", "lag_56",
    "rolling_mean_7", "rolling_mean_14", "rolling_mean_28", "rolling_mean_56",
    "rolling_std_28", "price", "price_change_7", "day_of_month",
    "month", "year", "wday", "is_weekend", "snap", "event_flag",
]
CATEGORICAL_FEATURES = ["item_id", "dept_id", "cat_id", "weekday", "event_type_1", "event_type_2"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "sales"
