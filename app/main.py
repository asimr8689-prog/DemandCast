"""DemandCast FastAPI application.

Run with: uvicorn app.main:app --reload
Docs available at /docs once running.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.schemas import (
    BatchForecastRequest,
    BatchForecastResponse,
    ForecastRequest,
    ForecastResponse,
    HealthResponse,
    ModelInfoResponse,
)
from config import METADATA_PATH, RAW_DATA_PATH
from src.data_loading import load_raw_data, series_keys
from src.predict import (
    ModelNotFoundError,
    SeriesNotFoundError,
    forecast_series,
    load_model_artifact,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("demandcast.api")

app = FastAPI(
    title="DemandCast",
    description="Time-series product demand forecasting API.",
    version="1.0.0",
)

_state: dict[str, object | None] = {"artifact": None, "history": None, "metadata": None}


@app.on_event("startup")
def startup_load_model() -> None:
    """Load the saved model artifact and demand history once at startup."""
    try:
        _state["artifact"] = load_model_artifact()
        _state["history"] = load_raw_data(RAW_DATA_PATH)
        if METADATA_PATH.exists():
            with open(METADATA_PATH) as f:
                _state["metadata"] = json.load(f)
        logger.info("Model loaded: %s", _state["artifact"]["selected_model_name"])
    except (ModelNotFoundError, FileNotFoundError) as exc:
        _state["artifact"] = None
        _state["history"] = None
        logger.warning("Model/data not available at startup: %s", exc)


def _require_state() -> tuple[dict, object]:
    artifact, history = _state.get("artifact"), _state.get("history")
    if artifact is None or history is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not available. Run `python train.py` first.",
        )
    return artifact, history


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    artifact, history = _state.get("artifact"), _state.get("history")
    known_series = len(series_keys(history)) if history is not None else None
    return HealthResponse(
        status="ok",
        model_loaded=artifact is not None,
        selected_model=artifact["selected_model_name"] if artifact else None,
        known_series=known_series,
    )


@app.get("/model/info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    _require_state()
    meta = _state.get("metadata")
    if not meta:
        raise HTTPException(status_code=503, detail="Model metadata not available.")
    return ModelInfoResponse(**meta)


@app.post("/forecast", response_model=ForecastResponse)
def forecast(request: ForecastRequest) -> ForecastResponse:
    artifact, history = _require_state()
    try:
        result = forecast_series(
            history, request.product_id, request.store_id, request.horizon, artifact=artifact
        )
    except SeriesNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Forecast failed")
        raise HTTPException(status_code=400, detail=f"Forecast failed: {exc}") from exc
    return ForecastResponse(**result)


@app.post("/forecast/batch", response_model=BatchForecastResponse)
def forecast_batch(request: BatchForecastRequest) -> BatchForecastResponse:
    if not request.requests:
        raise HTTPException(status_code=400, detail="requests must contain at least one item.")

    artifact, history = _require_state()
    forecasts = []
    for item in request.requests:
        try:
            result = forecast_series(
                history, item.product_id, item.store_id, item.horizon, artifact=artifact
            )
        except SeriesNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Batch forecast failed")
            raise HTTPException(status_code=400, detail=f"Batch forecast failed: {exc}") from exc
        forecasts.append(ForecastResponse(**result))
    return BatchForecastResponse(forecasts=forecasts)
