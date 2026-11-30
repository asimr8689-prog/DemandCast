"""API endpoint tests.

NOTE: these require `fastapi` and `httpx`, which could not be installed in
the sandbox this project was built in (no network/package-registry access
was available — see README "Limitations"). pytest.importorskip means these
tests are cleanly SKIPPED rather than failing when those packages are
absent, and will run for real once installed (`pip install -r
requirements.txt`).
"""

from __future__ import annotations

import pytest

httpx = pytest.importorskip("httpx")
pytest.importorskip("fastapi.testclient")

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_health_endpoint_reports_status(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "model_loaded" in body


def test_model_info_endpoint(client):
    response = client.get("/model/info")
    assert response.status_code in (200, 503)
    if response.status_code == 200:
        body = response.json()
        assert "selected_model_name" in body


def test_forecast_endpoint_known_series(client):
    response = client.get("/health").json()
    if not response["model_loaded"]:
        pytest.skip("Model artifact not available in this environment.")
    payload = {"product_id": "SKU-A101", "store_id": "STORE-01", "horizon": 7}
    result = client.post("/forecast", json=payload)
    assert result.status_code == 200
    body = result.json()
    assert len(body["forecast_values"]) == 7
    assert len(body["forecast_dates"]) == 7


def test_forecast_endpoint_unknown_series_returns_404(client):
    response = client.get("/health").json()
    if not response["model_loaded"]:
        pytest.skip("Model artifact not available in this environment.")
    payload = {"product_id": "NOT-REAL", "store_id": "NOWHERE", "horizon": 7}
    result = client.post("/forecast", json=payload)
    assert result.status_code == 404


def test_forecast_endpoint_invalid_horizon_returns_422(client):
    payload = {"product_id": "SKU-A101", "store_id": "STORE-01", "horizon": 999}
    result = client.post("/forecast", json=payload)
    assert result.status_code == 422


def test_batch_forecast_empty_returns_400(client):
    result = client.post("/forecast/batch", json={"requests": []})
    assert result.status_code == 400
