"""Central configuration: paths, feature lists, split/forecast settings, random seed."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

RAW_DATA_PATH = DATA_DIR / "demand_history.csv"
MODEL_PATH = MODELS_DIR / "forecast_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
EVALUATION_REPORT_PATH = REPORTS_DIR / "evaluation_report.json"

RANDOM_SEED = 42

# --- Dataset shape (kept in sync with data/generate_dataset.py) ---
PRODUCTS = ["SKU-A101", "SKU-B202", "SKU-C303", "SKU-D404", "SKU-E505"]
STORES = ["STORE-01", "STORE-02", "STORE-03"]
HISTORY_DAYS = 730  # 2 years of daily history

# --- Forecasting configuration ---
FORECAST_HORIZON = 14  # days ahead the service forecasts by default
TEST_HORIZON_DAYS = 56  # last N days per series held out for evaluation (8 weeks)
LAG_DAYS = [1, 2, 3, 7, 14, 21, 28]
ROLLING_WINDOWS = [7, 14, 28]

DATE_COL = "date"
SERIES_COLS = ["product_id", "store_id"]
TARGET_COL = "units_sold"
