"""media-qc-gate: Open-source empirical QC benchmark & fal.App gate for multi-model AI video."""

from media_qc_gate.gate import evaluate_media, format_markdown_report
from media_qc_gate.models import (
    GateThresholds,
    GateVerdict,
    MediaQcReport,
    MetricResult,
    MetricStatus,
)

__version__ = "0.1.0"
__all__ = [
    "__version__",
    "GateThresholds",
    "GateVerdict",
    "MediaQcReport",
    "MetricResult",
    "MetricStatus",
    "evaluate_media",
    "format_markdown_report",
]
