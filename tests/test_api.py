"""FastAPI endpoint tests using TestClient."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from api.main import app
from src.config import DISCLAIMER_TEXT, MODELS_DIR

FULL_SAMPLE = {
    "ph": 7.2,
    "Hardness": 195.0,
    "Solids": 20000.0,
    "Chloramines": 7.0,
    "Sulfate": 330.0,
    "Conductivity": 420.0,
    "Organic_carbon": 14.0,
    "Trihalomethanes": 66.0,
    "Turbidity": 4.0,
}


def _skip_if_model_missing() -> None:
    """Skip model-dependent API tests when trained artifacts are absent."""
    if not (MODELS_DIR / "best_model.joblib").is_file():
        pytest.skip("models/best_model.joblib not found; skipping API model test.")


def test_root_redirects_to_docs() -> None:
    """GET / returns a 3xx redirect whose Location ends with /docs."""
    with TestClient(app) as client:
        resp = client.get("/", follow_redirects=False)
    assert 300 <= resp.status_code < 400
    assert resp.headers["location"].endswith("/docs")


def test_health_endpoint() -> None:
    """GET /health returns 200 with status and model_loaded flag."""
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert isinstance(body["model_loaded"], bool)


def test_model_info_endpoint() -> None:
    """GET /model-info returns saved metadata when trained."""
    _skip_if_model_missing()
    with TestClient(app) as client:
        resp = client.get("/model-info")
    assert resp.status_code == 200
    body = resp.json()
    assert "best_model" in body
    assert "feature_order" in body


def test_predict_full_and_null_ph() -> None:
    """POST /predict succeeds for complete input and ph=null with Disclaimer."""
    _skip_if_model_missing()
    with TestClient(app) as client:
        resp_full = client.post("/predict", json=FULL_SAMPLE)
        assert resp_full.status_code == 200
        full_body = resp_full.json()
        assert full_body["prediction"] in (0, 1)
        assert full_body["label"] in {"Potable", "Non-potable"}
        assert 0.0 <= full_body["probability_potable"] <= 1.0
        assert full_body["disclaimer"] == DISCLAIMER_TEXT

        partial_sample = dict(FULL_SAMPLE, ph=None, Sulfate=None)
        resp_partial = client.post("/predict", json=partial_sample)
        assert resp_partial.status_code == 200
        partial_body = resp_partial.json()
        assert partial_body["prediction"] in (0, 1)
        assert "Disclaimer" in partial_body["disclaimer"]


@pytest.mark.parametrize(
    "bad_payload",
    [
        {**FULL_SAMPLE, "ph": 20.0},
        {**FULL_SAMPLE, "Hardness": -5.0},
        {**FULL_SAMPLE, "unknown_field": 1.0},
    ],
)
def test_predict_validation_errors_return_422(bad_payload: dict[str, float]) -> None:
    """Out-of-range ph, negative values, and extra fields return HTTP 422."""
    with TestClient(app) as client:
        resp = client.post("/predict", json=bad_payload)
    assert resp.status_code == 422


def test_predict_non_finite_json_returns_422() -> None:
    """Non-finite JSON numbers like NaN must return HTTP 422 instead of 500."""
    with TestClient(app) as client:
        resp = client.post(
            "/predict",
            content='{"Hardness": NaN}',
            headers={"Content-Type": "application/json"},
        )
    assert resp.status_code == 422


def test_predict_non_json_content_type_returns_422() -> None:
    """Non-JSON payloads retaining bytes in validation errors must return HTTP 422."""
    with TestClient(app) as client:
        resp = client.post(
            "/predict",
            content=b"{}",
            headers={"Content-Type": "text/plain"},
        )
    assert resp.status_code == 422


def test_predict_batch_endpoint_and_limit() -> None:
    """POST /predict-batch predicts up to 100 samples and rejects > 100."""
    _skip_if_model_missing()
    with TestClient(app) as client:
        resp = client.post(
            "/predict-batch",
            json={"samples": [FULL_SAMPLE, dict(FULL_SAMPLE, ph=None)]},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["count"] == 2
        assert len(body["predictions"]) == 2
        assert "Disclaimer" in body["disclaimer"]

        too_many = [FULL_SAMPLE] * 101
        resp_over = client.post("/predict-batch", json={"samples": too_many})
        assert resp_over.status_code == 422


def test_missing_model_returns_503(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """When models/best_model.joblib is absent, /predict returns 503 and /health reports false."""
    monkeypatch.setattr(api_main, "MODELS_DIR", tmp_path)
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json() == {"status": "ok", "model_loaded": False}

        pred_resp = client.post("/predict", json=FULL_SAMPLE)
        assert pred_resp.status_code == 503
        info_resp = client.get("/model-info")
        assert info_resp.status_code == 503
