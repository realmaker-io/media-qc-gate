"""Metric 2: Audio-Visual Lip-Sync Temporal Offset via cross-correlation."""

from __future__ import annotations

import math
from typing import Sequence

from PIL import Image

from media_qc_gate.models import GateThresholds, MetricResult


def _mouth_roi_motion(frames: Sequence[Image.Image]) -> list[float]:
    """Compute per-frame mean absolute luminance delta inside the lower-face / mouth ROI."""
    if len(frames) < 2:
        return []
    grays: list[bytes] = []
    for im in frames:
        w, h = im.size
        roi = im.crop((int(w * 0.28), int(h * 0.45), max(1, int(w * 0.72)), max(1, int(h * 0.82))))
        grays.append(roi.convert("L").resize((48, 36), Image.Resampling.BILINEAR).tobytes())

    motion = [0.0]
    n_pix = len(grays[0])
    for i in range(1, len(grays)):
        prev_b, cur_b = grays[i - 1], grays[i]
        diff = sum(abs(cur_b[j] - prev_b[j]) for j in range(n_pix)) / max(1, n_pix)
        motion.append(diff)
    return motion


def _mean_std(vals: Sequence[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    m = sum(vals) / len(vals)
    var = sum((x - m) ** 2 for x in vals) / len(vals)
    return m, math.sqrt(var)


def _pearson(a: Sequence[float], b: Sequence[float]) -> float:
    n = min(len(a), len(b))
    if n < 4:
        return 0.0
    ma, sa = _mean_std(a[:n])
    mb, sb = _mean_std(b[:n])
    if sa <= 1e-9 or sb <= 1e-9:
        return 0.0
    cov = sum((a[i] - ma) * (b[i] - mb) for i in range(n)) / n
    return max(-1.0, min(1.0, cov / (sa * sb)))


def measure_lipsync_offset(
    frames: Sequence[Image.Image],
    audio_rms: Sequence[float],
    *,
    bin_fps: float = 25.0,
    has_audio: bool = True,
    thresholds: GateThresholds | None = None,
) -> MetricResult:
    """Estimate A/V lip-sync temporal offset (ms) between speech RMS energy and mouth motion."""
    cfg = thresholds or GateThresholds()
    if not has_audio or not audio_rms:
        return MetricResult(
            name="lipsync_offset",
            status="SKIP",
            score=100.0,
            summary="Clip has no audio stream; lip-sync temporal offset skipped.",
            measurements={"has_audio": False},
        )

    n = min(len(frames), len(audio_rms))
    if n < 8:
        return MetricResult(
            name="lipsync_offset",
            status="SKIP",
            score=100.0,
            summary="Clip too short (<8 aligned frames) for temporal lip-sync correlation.",
            measurements={"aligned_frames": n, "has_audio": True},
        )

    aud = list(audio_rms[:n])
    _, aud_std = _mean_std(aud)
    aud_max = max(aud)
    active_ratio = sum(1 for x in aud if x > 0.025) / n
    if aud_max < 0.015 or aud_std < 0.004:
        return MetricResult(
            name="lipsync_offset",
            status="SKIP",
            score=100.0,
            summary="No modulated speech envelope detected (silent or steady ambient bed).",
            measurements={
                "has_audio": True,
                "audio_rms_max": round(aud_max, 4),
                "audio_rms_std": round(aud_std, 4),
                "speech_active_ratio": round(active_ratio, 3),
            },
        )

    mot = _mouth_roi_motion(frames[:n])
    _, mot_std = _mean_std(mot)
    mot_max = max(mot) if mot else 0.0
    if mot_max < 0.6 or mot_std < 0.12:
        return MetricResult(
            name="lipsync_offset",
            status="BLOCK",
            score=25.0,
            summary="Active speech detected while lower-face/mouth ROI shows near-zero motion.",
            measurements={
                "has_audio": True,
                "speech_active_ratio": round(active_ratio, 3),
                "mouth_motion_std": round(mot_std, 4),
                "offset_ms": None,
                "peak_correlation": 0.0,
            },
            defects=["flat_mouth_during_active_speech"],
        )

    max_lag = min(int(round(0.5 * bin_fps)), max(1, n // 3))
    best_lag = 0
    best_corr = -2.0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            corr = _pearson(aud[: n - lag], mot[lag:n])
        else:
            corr = _pearson(aud[-lag:n], mot[: n + lag])
        if corr > best_corr:
            best_corr = corr
            best_lag = lag

    offset_ms = round((best_lag / bin_fps) * 1000.0, 1)
    abs_ms = abs(offset_ms)

    defects: list[str] = []
    if best_corr < 0.15:
        status = "BLOCK"
        defects.append(f"uncorrelated_lipsync:r={best_corr:.3f}")
    elif abs_ms <= cfg.lipsync_offset_pass_ms and best_corr >= cfg.lipsync_min_correlation:
        status = "PASS"
    elif abs_ms <= cfg.lipsync_offset_warn_ms:
        status = "WARN"
        defects.append(f"lipsync_offset_warn:{offset_ms:+.1f}ms")
    else:
        status = "BLOCK"
        defects.append(f"lipsync_desync_exceeded:{offset_ms:+.1f}ms")

    penalty_ms = min(80.0, (abs_ms / 240.0) * 80.0)
    penalty_corr = 0.0 if best_corr >= cfg.lipsync_min_correlation else (cfg.lipsync_min_correlation - best_corr) * 120.0
    score = max(0.0, min(100.0, round(100.0 - penalty_ms - penalty_corr, 1)))

    return MetricResult(
        name="lipsync_offset",
        status=status,
        score=score,
        summary=(
            f"Estimated lip-sync offset {offset_ms:+.1f} ms "
            f"(peak A/V correlation r={best_corr:.3f} across {n} frames at {bin_fps:.1f} fps)."
        ),
        measurements={
            "has_audio": True,
            "aligned_frames": n,
            "bin_fps": round(bin_fps, 2),
            "offset_ms": offset_ms,
            "peak_correlation": round(best_corr, 4),
            "speech_active_ratio": round(active_ratio, 3),
            "mouth_motion_std": round(mot_std, 4),
        },
        defects=defects,
    )
