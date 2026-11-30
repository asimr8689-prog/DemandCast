"""Pydantic request/response schemas for the DemandCast API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ForecastRequest(BaseModel):
    """Request a demand forecast for one product/store series."""

    product_id: str = Field(..., description="Product SKU, e.g. 'SKU-A101'")
    store_id: str = Field(..., description="Store identifier, e.g. 'STORE-01'")
    horizon: int = Field(14, ge=1, le=90, description="Number of future days to forecast")

    model_config = {
        "json_schema_extra": {
            "example": {"product_id": "SKU-A101", "store_id": "STORE-01", "horizon": 14}
        }
    }


class BatchForecastRequest(BaseModel):
    requests: list[ForecastRequest]


class ForecastResponse(BaseModel):
    product_id: str
    store_id: str
    horizon: int
    method: str
    forecast_dates: list[str]
    forecast_values: list[float]


class BatchForecastResponse(BaseModel):
    forecasts: list[ForecastResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    selected_model: str | None = None
    known_series: int | None = None


class ModelInfoResponse(BaseModel):
    selected_model_name: str
    is_ml_model: bool
    best_ml_model_name: str
    feature_columns: list[str]
    test_horizon_days: int
    n_series: int
    n_train_rows: int
    n_test_rows: int
