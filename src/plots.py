"""Generate the report visualizations from a completed evaluation run."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import EVALUATION_REPORT_PATH, RAW_DATA_PATH, REPORTS_DIR, TARGET_COL
from src.data_loading import load_raw_data
from src.predict import forecast_series, load_model_artifact


def plot_model_comparison() -> Path:
    with open(EVALUATION_REPORT_PATH) as f:
        report = json.load(f)

    rows = []
    for name, m in report["baseline_results"].items():
        rows.append({"model": name, "sMAPE": m["smape"], "family": "baseline"})
    for name, m in report["ml_results"].items():
        rows.append({"model": name, "sMAPE": m["smape"], "family": "ML"})
    df = pd.DataFrame(rows).sort_values("sMAPE")

    colors = ["#4C72B0" if f == "ML" else "#B0B0B0" for f in df["family"]]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(df["model"], df["sMAPE"], color=colors)
    ax.set_xlabel("sMAPE on held-out test window (%, lower is better)")
    ax.set_title("Forecast model comparison — DemandCast")
    ax.invert_yaxis()
    for i, v in enumerate(df["sMAPE"]):
        ax.text(v + 0.3, i, f"{v:.1f}%", va="center")
    fig.tight_layout()
    out_path = REPORTS_DIR / "model_comparison.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def plot_sample_forecast(product_id: str = "SKU-A101", store_id: str = "STORE-01") -> Path:
    df = load_raw_data(RAW_DATA_PATH)
    artifact = load_model_artifact()
    series = df[(df["product_id"] == product_id) & (df["store_id"] == store_id)].sort_values("date")
    recent = series.tail(60)

    forecast = forecast_series(df, product_id, store_id, horizon=14, artifact=artifact)
    forecast_dates = pd.to_datetime(forecast["forecast_dates"])

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(recent["date"], recent[TARGET_COL], label="Actual (last 60 days)", color="#4C72B0")
    ax.plot(
        forecast_dates,
        forecast["forecast_values"],
        label=f"Forecast ({forecast['method']}, next 14 days)",
        color="#DD8452",
        linestyle="--",
        marker="o",
        markersize=3,
    )
    ax.axvline(recent["date"].max(), color="gray", linestyle=":", linewidth=1)
    ax.set_title(f"Demand forecast — {product_id} @ {store_id}")
    ax.set_ylabel("Units sold")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    out_path = REPORTS_DIR / "sample_forecast.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def main() -> None:
    p1 = plot_model_comparison()
    p2 = plot_sample_forecast()
    print(f"Wrote {p1}")
    print(f"Wrote {p2}")


if __name__ == "__main__":
    main()
