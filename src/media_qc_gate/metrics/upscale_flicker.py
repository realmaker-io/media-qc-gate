"""Metric 3: Upscale Temporal Flicker & High-Frequency Detail Stability."""

from __future__ import annotations

import math
from typing import Sequence

from PIL import Image

from media_qc_gate.models import GateThresholds, MetricResult


def _luma_and_hf_energy(frame: Image.Image) -> tuple[float, float]:
    """Compute mean luminance (0..255) and mean horizontal+vertical pixel gradient magnitude."""
    w, h = 128, 72
    gray = frame.convert("L").resize((w, h), Image.Resampling.BILINEAR).tobytes()
    mean_y = sum(gray) / len(gray)
    grad_sum = 0.0
    grad_count = 0
    for y in range(0, h - 1, 2):
        row = y * w
        next_row = (y + 1) * w
        for x in range(0, w - 1, 2):
            p = gray[row + x]
            grad_sum += abs(gray[row + x + 1] - p) + abs(gray[next_row + x] - p)
            grad_count += 2
    return mean_y, grad_sum / max(1, grad_count)


def measure_upscale_flicker(
    frames: Sequence[Image.Image],
    *,
    thresholds: GateThresholds | None = None,
) -> MetricResult:
    """Measure 2nd-order temporal luminance flicker and spatial detail shimmering."""
    cfg = thresholds or GateThresholds()
    if len(frames) < 4:
        return MetricResult(
            name="upscale_flicker",
            status="SKIP",
            score=100.0,
            summary="Fewer than 4 frames available for temporal flicker analysis.",
            measurements={"frames_evaluated": len(frames)},
        )

    lumas: list[float] = []
    hf_energies: list[float] = []
    for im in frames:
        y_val, hf_val = _luma_and_hf_energy(im)
        lumas.append(y_val)
        hf_energies.append(hf_val)

    second_diffs = [
        abs(lumas[i] - 2.0 * lumas[i - 1] + lumas[i - 2]) / 255.0
        for i in range(2, len(lumas))
    ]
    flicker_index = sum(second_diffs) / len(second_diffs)
    peak_flicker = max(second_diffs)

    hf_deltas = [hf_energies[i] - hf_energies[i - 1] for i in range(1, len(hf_energies))]
    hf_mean = sum(hf_energies) / len(hf_energies)
    d_mean = sum(hf_deltas) / len(hf_deltas)
    hf_std = math.sqrt(sum((d - d_mean) ** 2 for d in hf_deltas) / len(hf_deltas))
    detail_jitter = hf_std / max(hf_mean, 1.0)

    defects: list[str] = []
    if flicker_index > cfg.flicker_index_warn_max or detail_jitter > cfg.detail_jitter_warn_max:
        status = "BLOCK"
        if flicker_index > cfg.flicker_index_warn_max:
            defects.append(f"severe_temporal_flicker:index={flicker_index:.4f}")
        if detail_jitter > cfg.detail_jitter_warn_max:
            defects.append(f"severe_upscale_detail_jitter:ratio={detail_jitter:.3f}")
    elif flicker_index > cfg.flicker_index_pass_max or detail_jitter > cfg.detail_jitter_pass_max:
        status = "WARN"
        if flicker_index > cfg.flicker_index_pass_max:
            defects.append(f"moderate_temporal_flicker:index={flicker_index:.4f}")
        if detail_jitter > cfg.detail_jitter_pass_max:
            defects.append(f"moderate_upscale_detail_jitter:ratio={detail_jitter:.3f}")
    else:
        status = "PASS"

    p_flicker = min(65.0, (flicker_index / 0.08) * 65.0)
    p_jitter = min(35.0, (detail_jitter / 0.50) * 35.0)
    score = max(0.0, min(100.0, round(100.0 - p_flicker - p_jitter, 1)))

    return MetricResult(
        name="upscale_flicker",
        status=status,
        score=score,
        summary=(
            f"Flicker index {flicker_index:.4f} (peak {peak_flicker:.4f}) and "
            f"detail jitter {detail_jitter:.3f} across {len(frames)} frames."
        ),
        measurements={
            "frames_evaluated": len(frames),
            "flicker_index": round(flicker_index, 5),
            "peak_flicker": round(peak_flicker, 5),
            "detail_jitter": round(detail_jitter, 4),
            "mean_hf_energy": round(hf_mean, 3),
        },
        defects=defects,
    )
