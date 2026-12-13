"""Metric 1: Multi-cut & cross-angle Character Identity / Wardrobe Drift."""

from __future__ import annotations

import math
from typing import Callable, Sequence

from PIL import Image

from media_qc_gate.models import GateThresholds, MetricResult

EmbedderFn = Callable[[Image.Image], Sequence[float]]


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 1e-12:
        return vec
    return [x / norm for x in vec]


def _cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 1.0
    sim = max(-1.0, min(1.0, dot / (na * nb)))
    return 1.0 - sim


def _subject_crop(img: Image.Image) -> Image.Image:
    w, h = img.size
    box = (int(w * 0.20), int(h * 0.12), max(1, int(w * 0.80)), max(1, int(h * 0.88)))
    return img.crop(box).resize((64, 64), Image.Resampling.BILINEAR)


def _perceptual_features(img: Image.Image) -> tuple[list[float], list[float], list[float]]:
    """Zero-dependency perceptual subject descriptor (HSV color, centered RGB grid, edge profile)."""
    crop = _subject_crop(img)
    hsv = crop.convert("HSV")
    hsv_bytes = hsv.tobytes()
    h_bins = [0.0] * 18
    s_bins = [0.0] * 8
    v_bins = [0.0] * 8
    n_pix = len(hsv_bytes) // 3
    for i in range(0, len(hsv_bytes), 3):
        h_val, s_val, v_val = hsv_bytes[i], hsv_bytes[i + 1], hsv_bytes[i + 2]
        h_bins[min(17, h_val * 18 // 256)] += 1.0
        s_bins[min(7, s_val * 8 // 256)] += 1.0
        v_bins[min(7, v_val * 8 // 256)] += 1.0
    color_vec = _l2_normalize([x / max(1, n_pix) for x in (*h_bins, *s_bins, *v_bins)])

    grid = [b / 255.0 for b in crop.resize((4, 4), Image.Resampling.BILINEAR).tobytes()]
    mean_g = sum(grid) / max(1, len(grid))
    spatial_vec = _l2_normalize([x - mean_g for x in grid])

    gray = crop.convert("L").resize((32, 32), Image.Resampling.BILINEAR).tobytes()
    edge_bins = [0.0] * 8
    for y in range(1, 31):
        row = y * 32
        for x in range(1, 31):
            gx = gray[row + x + 1] - gray[row + x - 1]
            gy = gray[row + x + 32] - gray[row + x - 32]
            mag = math.hypot(gx, gy)
            if mag > 8.0:
                angle = math.atan2(gy, gx) + math.pi
                b_idx = min(7, int(angle / (2.0 * math.pi) * 8.0))
                edge_bins[b_idx] += mag
    edge_vec = _l2_normalize(edge_bins)
    return color_vec, spatial_vec, edge_vec


def measure_character_drift(
    frames: Sequence[Image.Image],
    *,
    reference_image: Image.Image | None = None,
    thresholds: GateThresholds | None = None,
    embedder: EmbedderFn | None = None,
    backend_name: str = "cpu_perceptual_v1",
) -> MetricResult:
    """Measure character identity & wardrobe cosine drift across cuts against an anchor frame."""
    cfg = thresholds or GateThresholds()
    if len(frames) < 2 and reference_image is None:
        return MetricResult(
            name="character_drift",
            status="SKIP",
            score=100.0,
            backend=backend_name,
            summary="Fewer than 2 frames available for cross-cut character drift evaluation.",
            measurements={"frames_evaluated": len(frames)},
        )

    anchor_img = reference_image if reference_image is not None else frames[0]
    target_frames = list(frames) if reference_image is not None else list(frames[1:])

    if embedder is not None:
        anchor_vec = list(embedder(anchor_img))
        drifts = [_cosine_distance(anchor_vec, list(embedder(f))) for f in target_frames]
    else:
        a_col, a_spa, a_edg = _perceptual_features(anchor_img)
        drifts = []
        for f in target_frames:
            f_col, f_spa, f_edg = _perceptual_features(f)
            d = 0.60 * _cosine_distance(a_col, f_col) + 0.25 * _cosine_distance(a_spa, f_spa) + 0.15 * _cosine_distance(a_edg, f_edg)
            drifts.append(min(1.0, max(0.0, d)))
    drifts_sorted = sorted(drifts)
    mean_drift = sum(drifts) / len(drifts)
    max_drift = drifts_sorted[-1]
    p90_drift = drifts_sorted[min(len(drifts_sorted) - 1, int(len(drifts_sorted) * 0.90))]

    defects: list[str] = []
    if max_drift <= cfg.character_drift_pass_max:
        status = "PASS"
    elif max_drift <= cfg.character_drift_warn_max:
        status = "WARN"
        defects.append(f"moderate_character_drift:max={max_drift:.3f}")
    else:
        status = "BLOCK"
        defects.append(f"severe_character_drift:max={max_drift:.3f}")

    score = max(0.0, min(100.0, round(100.0 * (1.0 - max_drift / 0.55), 1)))
    return MetricResult(
        name="character_drift",
        status=status,
        score=score,
        backend=backend_name,
        summary=(
            f"Max subject drift {max_drift:.3f} (mean {mean_drift:.3f}, p90 {p90_drift:.3f}) "
            f"across {len(target_frames)} evaluated frames."
        ),
        measurements={
            "frames_evaluated": len(target_frames),
            "anchor_mode": "external_reference" if reference_image is not None else "first_frame",
            "mean_drift": round(mean_drift, 4),
            "p90_drift": round(p90_drift, 4),
            "max_drift": round(max_drift, 4),
        },
        defects=defects,
    )
