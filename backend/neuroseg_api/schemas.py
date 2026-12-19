"""Pydantic models: the API's public contract (also drives the OpenAPI schema)."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class JobStatus(StrEnum):
    queued = "queued"
    running = "running"
    done = "done"
    failed = "failed"


class SegmentOptions(BaseModel):
    model: str | None = Field(None, description="Model name from /api/models (default if empty)")
    tta: bool = Field(False, description="Average with the horizontally flipped prediction")
    uncertainty: bool = Field(True, description="MC-dropout predictive entropy map")
    explain: bool = Field(True, description="Grad-CAM map on the deepest encoder stage")
    threshold: float | None = Field(None, ge=0.05, le=0.95, description="Mask threshold")


class JobCreated(BaseModel):
    job_id: str
    status: JobStatus
    status_url: str
    result_url: str
    expires_in_s: int


class JobInfo(BaseModel):
    job_id: str
    status: JobStatus
    model: str
    source: str = Field(description="'upload' or 'demo:<case id>'")
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None
    queue_position: int | None = None
    error: str | None = None


class Layers(BaseModel):
    image: str = Field(description="Metadata-free input slice, PNG data URL")
    probability: str = Field(description="Per-pixel tumor probability, 8-bit gray PNG data URL")
    mask: str = Field(description="Binary mask (0/255) at the chosen threshold, PNG data URL")
    uncertainty: str | None = Field(None, description="Predictive entropy (bits × 255)")
    gradcam: str | None = Field(None, description="Grad-CAM, min-max normalised")


class SegmentResult(BaseModel):
    job_id: str
    model: str
    source: str
    options: SegmentOptions
    image: dict[str, int]
    layers: Layers
    stats: dict[str, Any]
    timing_ms: dict[str, float]
    warnings: list[str]
    reference_mask: str | None = Field(None, description="Expert mask (demo cases only)")
    reference_dice: float | None = Field(None, description="Dice vs the expert mask (demo only)")
    disclaimer: str


class ModelInfo(BaseModel):
    name: str
    architecture: str
    recipe: str
    params: int
    img_size: int
    threshold: float
    size_mb: float | None
    capabilities: dict[str, bool]
    test_metrics: dict[str, Any]
    fp_slice_rate: dict[str, Any] | float | None = None
    uncertainty_eval: dict[str, Any] | None = None
    parity: dict[str, Any] | None = None


class ModelsResponse(BaseModel):
    default: str
    models: list[ModelInfo]
    disclaimer: str


class DemoCase(BaseModel):
    id: str
    title: str
    description: str
    tumor_px: int
    reference_dice_resnet34: float
    image_url: str
    mask_url: str


class DemoResponse(BaseModel):
    source: str
    note: str
    cases: list[DemoCase]


class Health(BaseModel):
    status: str
    version: str


class Ready(BaseModel):
    ready: bool
    models: list[str]
    store: bool
    queue_depth: int
    mode: str


class ErrorBody(BaseModel):
    detail: str
