"""Pydantic request and response schemas for the Water Quality API."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class WaterSample(BaseModel):
    """Input measurements for a single water quality screening sample."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    ph: Optional[float] = Field(default=None, ge=0.0, le=14.0, description="pH (0-14)")
    Hardness: Optional[float] = Field(default=None, ge=0.0, description="Hardness (mg/L)")
    Solids: Optional[float] = Field(default=None, ge=0.0, description="Total dissolved solids (ppm)")
    Chloramines: Optional[float] = Field(default=None, ge=0.0, description="Chloramines (ppm)")
    Sulfate: Optional[float] = Field(default=None, ge=0.0, description="Sulfate (mg/L)")
    Conductivity: Optional[float] = Field(default=None, ge=0.0, description="Conductivity (uS/cm)")
    Organic_carbon: Optional[float] = Field(default=None, ge=0.0, description="Organic carbon (ppm)")
    Trihalomethanes: Optional[float] = Field(default=None, ge=0.0, description="Trihalomethanes (ug/L)")
    Turbidity: Optional[float] = Field(default=None, ge=0.0, description="Turbidity (NTU)")


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    model_loaded: bool


class PredictionResponse(BaseModel):
    """Single-sample prediction response with educational disclaimer."""

    prediction: int
    label: str
    probability_potable: float
    disclaimer: str


class BatchPredictionRequest(BaseModel):
    """Batch prediction request payload (1 to 100 samples)."""

    model_config = ConfigDict(extra="forbid")

    samples: list[WaterSample] = Field(..., min_length=1, max_length=100)


class BatchPredictionResponse(BaseModel):
    """Batch prediction response with count and disclaimer."""

    predictions: list[PredictionResponse]
    count: int
    disclaimer: str
