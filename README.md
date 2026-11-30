# DemandCast — Time-Series Product Demand Forecasting

An end-to-end machine learning application that forecasts future product
demand from historical sales, built with a real (not notebook-only)
engineering workflow: data generation/validation → feature engineering
(lags, rolling windows, calendar signals) → baseline and ML model
comparison on a time-based held-out window → evaluation/visualization → a
FastAPI forecasting service that produces real multi-step-ahead forecasts.

## 1. Problem statement and use case

Forecasting how much of each product will sell in the coming days or weeks
is one of the most common applied-ML problems in retail and supply chain,
because it directly drives inventory, staffing and purchasing decisions.
The goal here is a per-SKU, per-store daily demand forecast — "how many
units of SKU-A101 will STORE-01 sell over the next 14 days?" — exposed
through an API a replenishment or planning system could call.

## 2. Dataset source, description and limitations

**No internet access was available in the environment this project was
built in**, so a real public retail-demand dataset (e.g. Kaggle's "Store
Item Demand Forecasting Challenge" or the M5 competition dataset) could not
be downloaded. Instead, `data/generate_dataset.py` generates a
**synthetic but realistic** daily demand history: **10,950 rows** = 5
products x 3 stores x 730 days (2 years), with the kinds of structure a
real retail series has, not pure randomness:

- Product-specific **trend** (growth or decline per year).
- **Weekly seasonality** (weekend uplift, strongest for grocery) and
  **yearly seasonality** (smooth sinusoidal curve, phase/amplitude varies
  by category: electronics, apparel, grocery).
- **Fixed-date holiday effects** (Black Friday, Christmas, Thanksgiving,
  Independence Day, etc.), category-specific — e.g. Black Friday roughly
  triples electronics demand but has no special grocery effect.
- **Promotions** (~4% of days, in 3–5 day blocks) with a price cut and an
  extra demand lift, and **price elasticity** — demand responds to price
  changes relative to each product's base price.
- **Poisson count noise** (units sold is a non-negative count, not a
  continuous quantity) and **~1.5% random stockout days** where sales are
  zeroed regardless of underlying demand — real inventory data has exactly
  this kind of censoring, and a forecasting pipeline needs to not blindly
  treat a stockout as "true" zero demand.

Full column documentation: `data/README.md`.

**Limitation:** because the data is synthetic, the exact magnitude of
trend/seasonality/promotion effects is a simplified version of real-world
retail dynamics, and the reported accuracy describes how well the pipeline
recovers the synthetic signal — not how a real retailer's demand would
behave. The code and workflow (feature engineering, model comparison, API)
transfer directly to a real sales-history CSV with the same column names.

## 3. Project architecture and workflow

```
data/            dataset generator + generated CSV + data dictionary
src/             data loading, feature engineering, baselines, training, evaluation, prediction
app/             FastAPI application (schemas + routes)
models/          saved model artifact (.joblib) + metadata (.json)
reports/         evaluation_report.json, model_comparison.png, sample_forecast.png
tests/           pytest suite (unit + API)
train.py         orchestrates the full training pipeline end to end
main.py          runs the FastAPI app with uvicorn
config.py        paths, dataset shape, forecast horizon, lag/rolling window config, seed
```

Workflow: `train.py` loads the raw CSV → validates its schema
(`src/data_loading.py`) → builds calendar + per-series lag/rolling features
(`src/features.py`, carefully shifted so no feature at day *t* ever sees
day *t*'s own target) → splits the **last 56 days of every series** off as
a held-out test window (`time_based_split`, a true time-based split, not a
random one — this is the standard way to backtest a forecasting model
without leaking the future into training) → evaluates **4 classical
baselines** and **3 tuned ML models** on that same window → selects the
best by **sMAPE** → saves the winning model artifact and a full evaluation
report. The FastAPI app (`app/main.py`) loads that saved artifact once at
startup and calls `src/predict.py`, which does genuine **recursive
multi-step forecasting**: each predicted day is fed back in as if it were
observed, so the lag/rolling features for day *t+2* see the model's own
prediction for day *t+1*.

## 4. Feature engineering

- **Calendar features**: day of week, weekend flag, month, week of year,
  day of year, a fixed-date holiday flag, and smooth sine/cosine yearly-
  seasonality signals.
- **Lag features**: `lag_1, lag_2, lag_3, lag_7, lag_14, lag_21, lag_28` —
  the actual demand 1 to 28 days earlier for that exact (product, store)
  series.
- **Rolling features**: 7/14/28-day rolling mean and standard deviation,
  computed on the series *shifted by one day first*, so they never include
  the current day's own value.
- **Exogenous features**: price and promotion flag.
- **Categorical features**: `product_id` and `store_id`, one-hot encoded —
  this is a **global model** trained jointly across every series rather
  than one model per SKU, which lets it share learned seasonal/promotional
  patterns across products while still being able to tell series apart.

## 5. Baseline and ML methods compared

| Family | Method | Notes |
|---|---|---|
| Baseline | Naive | Forecast = last observed value |
| Baseline | Seasonal naive | Forecast = value from exactly 7 days ago, tiled |
| Baseline | Moving average | Flat mean of the last 7 observed values |
| Baseline | Holt-Winters | Additive trend + weekly seasonality; uses `statsmodels.ExponentialSmoothing` when installed, with a hand-written additive-triple-exponential-smoothing fallback otherwise (see §8 — this project's environment used the fallback) |
| ML | Ridge Regression | `GridSearchCV` over `alpha ∈ {0.5, 1, 5}` |
| ML | Random Forest | `GridSearchCV` over `n_estimators ∈ {150, 300}`, `max_depth ∈ {None, 10}` |
| ML | Gradient Boosting | `GridSearchCV` over `n_estimators ∈ {100, 200}`, `learning_rate ∈ {0.05, 0.1}` |

All three ML models are tuned with 3-fold `TimeSeriesSplit` cross-validation
(never a random/shuffled split, which would leak future data into a fold's
training set) scored on negative MAE. Baselines are evaluated per series
(one forecast per product/store combination over its own 56-day test
window) and pooled; ML models are evaluated on the same pooled 56-day
window using true historical lag values ("one-step-ahead" backtesting) —
documented as a deliberate simplification in §9.

## 6. Actual model comparison results

From the real run of `train.py` against the generated dataset (840 pooled
test-window rows across 15 series; full detail in
`reports/evaluation_report.json`, chart in `reports/model_comparison.png`):

| Model | MAE | RMSE | sMAPE | MAPE |
|---|---|---|---|---|
| Naive | 13.07 | 18.30 | 28.64% | 82.23% |
| Holt-Winters | 10.79 | 15.11 | 25.55% | 75.80% |
| Moving average | 10.89 | 15.90 | 22.56% | 81.89% |
| Seasonal naive | 9.93 | 14.21 | 22.10% | 77.12% |
| Ridge Regression | 7.05 | 10.48 | 15.68% | 78.24% |
| **Gradient Boosting** | **7.04** | 10.37 | **15.64%** | 79.98% |
| Random Forest | 7.01 | **10.19** | 15.72% | 77.04% |

![Model comparison](reports/model_comparison.png)

## 7. Selected model and selection reasoning

**Gradient Boosting** was selected — lowest sMAPE (15.64%) of all 7
candidates, essentially tied with Ridge and Random Forest (all three ML
models landed within 0.1 points of each other on sMAPE), but meaningfully
and consistently ahead of every classical baseline (which ranged
22–29% sMAPE). sMAPE was used as the selection metric rather than plain
MAPE because several series have genuine zero-demand (stockout) days,
which make plain MAPE's denominator blow up; sMAPE stays bounded and
comparable across products with very different sales volumes (20–65 base
units/day). The practical takeaway: lag/rolling/calendar features plus a
model that can learn nonlinear interactions between them (promotions,
holidays, day-of-week, recent trend) cut forecast error by roughly **30%**
relative to the best naive-style baseline.

## 8. Example forecast

A 14-day forecast for `SKU-A101 @ STORE-01`, generated by the actual
trained model via `src/predict.py`'s recursive multi-step forecasting:

![Sample forecast](reports/sample_forecast.png)

## 9. Installation and setup

```bash
python -m venv .venv && source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## 10. How to regenerate data and train the model

```bash
python data/generate_dataset.py   # regenerate data/demand_history.csv (optional — already included)
python train.py                   # full pipeline: features -> baselines -> ML comparison -> save
python src/plots.py                # regenerate reports/*.png from the saved model + report
```

This writes `models/forecast_model.joblib`, `models/model_metadata.json`,
and `reports/evaluation_report.json`.

## 11. How to run the API

```bash
python main.py
# or: uvicorn app.main:app --reload
```

Interactive docs: http://127.0.0.1:8000/docs

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | App + model health, number of known series |
| `/forecast` | POST | Forecast one product/store series for N future days |
| `/forecast/batch` | POST | Forecast multiple series in one request |
| `/model/info` | GET | Selected model, feature list, train/test sizes |

## 12. Example requests

```bash
curl -X POST http://127.0.0.1:8000/forecast \
  -H "Content-Type: application/json" \
  -d '{"product_id": "SKU-A101", "store_id": "STORE-01", "horizon": 14}'
```

Response (shape): `{"product_id": "SKU-A101", "store_id": "STORE-01", "horizon": 14, "method": "Gradient Boosting", "forecast_dates": [...], "forecast_values": [...]}`

Batch: same shape, wrapped as `{"requests": [ {...}, {...} ]}` to
`/forecast/batch`.

Unknown `product_id`/`store_id` → `404`. `horizon` outside `1–90` → `422`
(Pydantic validation).

## 13. Testing instructions

```bash
pytest -v
ruff check .
```

**Actual results from this build** (not estimated): **41 passed, 1
skipped** (`tests/test_api.py`, as a whole module), `ruff check .` →
**All checks passed!**. Covered: dataset generation (shape, reproducibility
with a fixed seed, no missing values, promo/stockout days present),
schema validation (missing columns, empty file, negative sales,
duplicate rows), feature engineering (no target leakage in lag/rolling
features — verified by directly checking `lag_1` equals the prior day's
real value and that rolling means exclude the current day, NaN burn-in for
insufficient history), the four baseline forecasting methods (including
the Holt-Winters statsmodels/manual-fallback switch), evaluation metrics
(hand-computed MAE/RMSE sanity checks, sMAPE boundedness/symmetry, MAPE's
zero-division handling), the full training/model-selection pipeline
(time-based split correctness, baseline evaluation, ML `GridSearchCV`
comparison and best-model selection by sMAPE), and recursive multi-step
prediction (correct forecast length, non-negative values, consecutive
future dates, unknown-series error handling, a working baseline-only
prediction path with no ML pipeline at all).

The one skipped module is `tests/test_api.py`: `fastapi` and `httpx` could
not be installed in the sandbox this project was built in (see
Limitations), so `pytest.importorskip` cleanly skips those 6 tests instead
of failing. They will run for real once `fastapi`/`httpx` are installed
(`pip install -r requirements.txt`) — the endpoint code was written and
reviewed as carefully as every other part of this project, and the
forecasting logic it calls (`src/predict.py`) is fully tested and passing
directly.

## 14. Limitations, potential bias and future improvements

**Limitations:**

- **No network access while building this project.** `fastapi`, `httpx`,
  and `statsmodels` were not pre-installed, and `pip install` could not
  reach PyPI, so (a) the dataset is synthetic rather than a downloaded
  real-world one (see §2), (b) the Holt-Winters baseline ran on this
  project's own hand-written additive-triple-exponential-smoothing
  fallback rather than `statsmodels.ExponentialSmoothing` — the code
  automatically switches to the real `statsmodels` implementation the
  moment it's installed, with no other changes needed (see
  `src/baselines.holt_winters_forecast`) — and (c) the 6 FastAPI endpoint
  tests could not actually be executed here (§13). `ruff` turned out to
  already be present and was run for real with a clean result.
- **ML model comparison uses one-step-ahead backtesting**, i.e. test-window
  predictions use the *true* historical lag/rolling values rather than
  the model's own prior predictions. This is standard practice for
  comparing candidate models, but it means the reported 15.6% sMAPE is an
  optimistic estimate of real multi-step forecast error — the deployed
  `/forecast` endpoint instead does genuine **recursive** forecasting
  (each day's prediction feeds the next day's features), whose error
  compounds over the horizon; a 1-day-ahead forecast will typically be
  noticeably more accurate than a 14-day-ahead one.
- **Price and promotion are assumed constant into the future** (last known
  price, no promotion) during recursive forecasting, since the model has
  no way to know a planning system's future pricing/promotion calendar. A
  real deployment would pass planned future price/promotion values in as
  exogenous inputs to the API instead.
- **sMAPE near-tie between the three ML models** (15.64–15.72%) means the
  "winner" is sensitive to the random seed and exact hyperparameter grid;
  any of the three would be a reasonable production choice.

**Potential bias:** a global model trained across all 5 products means a
high-volume product's error signal can dominate gradient updates relative
to a low-volume one; per-series error should be monitored in production
(see `reports/evaluation_report.json` for pooled, not per-series, metrics)
so a consistently underperforming SKU doesn't go unnoticed.

**Future improvements:** per-series error breakdown and a confidence
interval/quantile forecast (e.g. via `GradientBoostingRegressor`'s
`quantile` loss) rather than a single point forecast; true walk-forward
(recursive) backtesting for model selection, not just one-step-ahead;
accepting planned future price/promotion/holiday calendars as API inputs;
hierarchical reconciliation across the product/store/total levels; and
model/data-drift monitoring once in production.
