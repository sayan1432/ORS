"""FastAPI application serving pre-trained Water Quality classification models."""

from __future__ import annotations

import json
import math
import os
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import joblib
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse

from api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    PredictionResponse,
    WaterSample,
)
from src.config import DISCLAIMER_TEXT, MODELS_DIR
from src.predict import predict_sample


def _get_cors_origins() -> list[str]:
    """Parse configurable CORS origins from ORS_CORS_ORIGINS env variable."""
    raw = os.environ.get("ORS_CORS_ORIGINS", "http://localhost")
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins or ["http://localhost"]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the saved pipeline and metadata once on application startup."""
    model_path = MODELS_DIR / "best_model.joblib"
    meta_path = MODELS_DIR / "model_metadata.json"

    app.state.model = joblib.load(model_path) if model_path.is_file() else None
    if meta_path.is_file():
        app.state.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        app.state.metadata = None
    yield
    app.state.model = None
    app.state.metadata = None


app = FastAPI(
    title="Water Quality Prediction API",
    description=(
        "Educational binary water potability screening API. "
        "NOT a substitute for official laboratory water testing."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_get_cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def _sanitize_validation_value(value: Any) -> Any:
    """Recursively convert non-finite floats, bytes, or exceptions for 422 responses."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, dict):
        return {k: _sanitize_validation_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_validation_value(v) for v in value]
    if isinstance(value, BaseException):
        return str(value)
    return value


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return HTTP 422 with JSON-safe details even on non-finite float inputs."""
    del request
    return JSONResponse(
        status_code=422,
        content={"detail": _sanitize_validation_value(exc.errors())},
    )


def _require_model(request: Request) -> Any:
    """Return loaded pipeline from app state or raise HTTP 503 if unavailable."""
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Train the model first with 'python -m src.train'.",
        )
    return model


@app.get("/", include_in_schema=False)
def root_redirect() -> RedirectResponse:
    """Redirect the API root path to the interactive Swagger docs."""
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Return service health and whether the prediction model is loaded."""
    model_loaded = getattr(request.app.state, "model", None) is not None
    return HealthResponse(status="ok", model_loaded=model_loaded)


@app.get("/model-info")
def model_info(request: Request) -> dict[str, Any]:
    """Return saved model metadata from models/model_metadata.json."""
    metadata = getattr(request.app.state, "metadata", None)
    if metadata is None:
        raise HTTPException(
            status_code=503,
            detail="Model metadata unavailable. Train the model first with 'python -m src.train'.",
        )
    return metadata


@app.post("/predict", response_model=PredictionResponse)
def predict(sample: WaterSample, request: Request) -> PredictionResponse:
    """Predict potability for a single water sample."""
    model = _require_model(request)
    res = predict_sample(sample.model_dump(), model=model)
    return PredictionResponse(
        prediction=res["prediction"],
        label=res["label"],
        probability_potable=res["probability_potable"],
        disclaimer=DISCLAIMER_TEXT,
    )


@app.post("/predict-batch", response_model=BatchPredictionResponse)
def predict_batch(
    payload: BatchPredictionRequest, request: Request
) -> BatchPredictionResponse:
    """Predict potability for a batch of up to 100 water samples."""
    model = _require_model(request)
    predictions: list[PredictionResponse] = []
    for item in payload.samples:
        res = predict_sample(item.model_dump(), model=model)
        predictions.append(
            PredictionResponse(
                prediction=res["prediction"],
                label=res["label"],
                probability_potable=res["probability_potable"],
                disclaimer=DISCLAIMER_TEXT,
            )
        )
    return BatchPredictionResponse(
        predictions=predictions,
        count=len(predictions),
        disclaimer=DISCLAIMER_TEXT,
    )
