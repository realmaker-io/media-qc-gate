"""Typed Pydantic v2 schemas for media-qc-gate reports, metrics, thresholds, and benchmarks."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

GateVerdict = Literal["PASS", "WARN", "BLOCK"]
MetricStatus = Literal["PASS", "WARN", "BLOCK", "SKIP"]


class GateThresholds(BaseModel):
    """Configurable pass/warn/block boundaries for all four empirical QC metrics."""

    # Metric 1: Character drift across cuts/angles (cosine distance 0..1)
    character_drift_pass_max: float = 0.18
    character_drift_warn_max: float = 0.30

    # Metric 2: Lip-sync temporal offset (milliseconds & minimum positive correlation)
    lipsync_offset_pass_ms: float = 80.0
    lipsync_offset_warn_ms: float = 150.0
    lipsync_min_correlation: float = 0.25

    # Metric 3: Upscale temporal flicker (2nd-order luma oscillation & detail jitter)
    flicker_index_pass_max: float = 0.018
    flicker_index_warn_max: float = 0.040
    detail_jitter_pass_max: float = 0.16
    detail_jitter_warn_max: float = 0.32

    # Metric 4: Physical vocation & realism physics
    min_short_edge_px: int = 480
    max_blown_white_pct: float = 0.18
    max_crushed_black_pct: float = 0.22
    min_sharpness_gradient: float = 1.8
    max_true_peak_dbtp: float = -0.5
    max_vfr_drift_pct: float = 5.0
    max_motion_jump_ratio: float = 7.5


class StreamMetadata(BaseModel):
    """Deterministic container and stream properties from ffprobe."""

    width: int = 0
    height: int = 0
    duration_sec: float = 0.0
    fps: float = 0.0
    avg_fps: float = 0.0
    is_vfr: bool = False
    video_codec: str = ""
    audio_codec: str = ""
    has_audio: bool = False
    integrated_lufs: float | None = None
    true_peak_dbtp: float | None = None


class MetricResult(BaseModel):
    """Empirical output of one QC metric module."""

    name: str
    status: MetricStatus
    score: float = Field(ge=0.0, le=100.0)
    backend: str = "cpu_perceptual_v1"
    summary: str
    measurements: dict[str, Any] = Field(default_factory=dict)
    defects: list[str] = Field(default_factory=list)


class MediaQcReport(BaseModel):
    """Complete deterministic JSON report emitted by CLI, Python SDK, and fal.App."""

    schema_version: str = "media-qc-gate/v0.1"
    generated_at_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    media_path: str
    model_tag: str = ""
    vocation_domain: str = ""
    verdict: GateVerdict
    overall_score: float = Field(ge=0.0, le=100.0)
    stream: StreamMetadata
    metrics: dict[str, MetricResult]
    defects: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)


class BenchmarkCaseResult(BaseModel):
    """One reproducible evaluation row in a multi-model or ablation benchmark run."""

    case_id: str
    label: str
    expected_verdict: GateVerdict
    actual_verdict: GateVerdict
    matched_expectation: bool
    overall_score: float
    character_drift_max: float | None = None
    lipsync_offset_ms: float | None = None
    flicker_index: float | None = None
    realism_score: float | None = None
    elapsed_ms: float = 0.0
    defects: list[str] = Field(default_factory=list)


class BenchmarkSummary(BaseModel):
    """Aggregated empirical benchmark report exported for research publications."""

    schema_version: str = "media-qc-gate-benchmark/v0.1"
    generated_at_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    total_cases: int
    matched_cases: int
    accuracy_pct: float
    cases: list[BenchmarkCaseResult]
