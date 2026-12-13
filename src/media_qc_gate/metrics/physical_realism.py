"""Metric 4: Physical Vocation & Realism Checks (cadence, exposure, sharpness, continuity, loudness)."""

from __future__ import annotations

from typing import Sequence

from PIL import Image

from media_qc_gate.models import GateThresholds, MetricResult, StreamMetadata


def _frame_physics(frames: Sequence[Image.Image]) -> dict[str, float]:
    w, h = 128, 72
    grays = [im.convert("L").resize((w, h), Image.Resampling.BILINEAR).tobytes() for im in frames]
    total_pix = w * h * len(grays)
    blown = 0
    crushed = 0
    sharp_sum = 0.0
    sharp_cnt = 0

    for g in grays:
        for px in g:
            if px >= 252:
                blown += 1
            elif px <= 4:
                crushed += 1
        for y in range(0, h - 1, 2):
            row = y * w
            nxt = (y + 1) * w
            for x in range(0, w - 1, 2):
                p = g[row + x]
                sharp_sum += abs(g[row + x + 1] - p) + abs(g[nxt + x] - p)
                sharp_cnt += 2

    diffs: list[float] = []
    n_pix = w * h
    for i in range(1, len(grays)):
        a, b = grays[i - 1], grays[i]
        diffs.append(sum(abs(b[j] - a[j]) for j in range(n_pix)) / n_pix)

    if diffs:
        sorted_d = sorted(diffs)
        median_d = sorted_d[len(sorted_d) // 2]
        max_d = sorted_d[-1]
        jump_ratio = max_d / max(median_d, 0.8)
    else:
        median_d = 0.0
        max_d = 0.0
        jump_ratio = 0.0

    return {
        "blown_white_pct": round(blown / max(1, total_pix), 4),
        "crushed_black_pct": round(crushed / max(1, total_pix), 4),
        "mean_sharpness": round(sharp_sum / max(1, sharp_cnt), 3),
        "median_frame_diff": round(median_d, 3),
        "max_frame_diff": round(max_d, 3),
        "motion_jump_ratio": round(jump_ratio, 3),
    }


def measure_physical_realism(
    frames: Sequence[Image.Image],
    stream: StreamMetadata,
    *,
    thresholds: GateThresholds | None = None,
) -> MetricResult:
    """Audit physical broadcast & visual realism properties critical to real-world vocation footage."""
    cfg = thresholds or GateThresholds()
    if not frames:
        return MetricResult(
            name="physical_realism",
            status="BLOCK",
            score=0.0,
            summary="No decodable video frames found.",
            defects=["no_video_frames"],
        )

    phys = _frame_physics(frames)
    defects: list[str] = []
    penalty = 0.0
    critical = False

    short_edge = min(stream.width, stream.height)
    if short_edge > 0 and short_edge < cfg.min_short_edge_px:
        defects.append(f"low_resolution:{stream.width}x{stream.height}")
        penalty += 30.0
        critical = True

    if stream.is_vfr:
        defects.append(f"variable_frame_rate:r={stream.fps},avg={stream.avg_fps}")
        penalty += 25.0
        critical = True

    if phys["blown_white_pct"] > cfg.max_blown_white_pct:
        defects.append(f"blown_white_clipping:{phys['blown_white_pct']:.1%}")
        penalty += 25.0
        critical = True

    if phys["crushed_black_pct"] > cfg.max_crushed_black_pct:
        defects.append(f"crushed_black_clipping:{phys['crushed_black_pct']:.1%}")
        penalty += 20.0

    if phys["mean_sharpness"] < cfg.min_sharpness_gradient:
        defects.append(f"plastic_smeared_texture:sharpness={phys['mean_sharpness']:.2f}")
        penalty += 25.0
        critical = True

    if phys["max_frame_diff"] > 18.0 and phys["motion_jump_ratio"] > cfg.max_motion_jump_ratio:
        defects.append(f"abrupt_motion_teleport:ratio={phys['motion_jump_ratio']:.2f}")
        penalty += 15.0

    if stream.has_audio and stream.true_peak_dbtp is not None and stream.true_peak_dbtp > cfg.max_true_peak_dbtp:
        defects.append(f"audio_true_peak_clip:{stream.true_peak_dbtp:.2f}dBTP")
        penalty += 15.0

    score = max(0.0, min(100.0, round(100.0 - penalty, 1)))
    if critical or score < 60.0:
        status = "BLOCK"
    elif defects or score < 85.0:
        status = "WARN"
    else:
        status = "PASS"

    return MetricResult(
        name="physical_realism",
        status=status,
        score=score,
        summary=(
            f"{stream.width}x{stream.height} {'VFR' if stream.is_vfr else 'CFR'} · "
            f"sharpness {phys['mean_sharpness']:.2f}, blown white {phys['blown_white_pct']:.1%}, "
            f"crushed black {phys['crushed_black_pct']:.1%}."
        ),
        measurements={
            "width": stream.width,
            "height": stream.height,
            "is_vfr": stream.is_vfr,
            "integrated_lufs": stream.integrated_lufs,
            "true_peak_dbtp": stream.true_peak_dbtp,
            **phys,
        },
        defects=defects,
    )
