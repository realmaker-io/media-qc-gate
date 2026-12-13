"""Main QC gate orchestrator combining all 4 empirical metrics into deterministic verdicts."""

from __future__ import annotations

from pathlib import Path

from media_qc_gate.metrics import (
    measure_character_drift,
    measure_lipsync_offset,
    measure_physical_realism,
    measure_upscale_flicker,
)
from media_qc_gate.metrics.character_drift import EmbedderFn
from media_qc_gate.models import (
    GateThresholds,
    GateVerdict,
    MediaQcReport,
    MetricResult,
)
from media_qc_gate.probe import (
    extract_audio_rms_envelope,
    load_reference_image,
    probe_stream,
    sample_rgb_frames,
)

METRIC_WEIGHTS: dict[str, float] = {
    "character_drift": 0.30,
    "lipsync_offset": 0.25,
    "upscale_flicker": 0.20,
    "physical_realism": 0.25,
}


def _build_recommendations(metrics: dict[str, MetricResult]) -> list[str]:
    recs: list[str] = []
    cd = metrics["character_drift"]
    if cd.status in ("WARN", "BLOCK"):
        recs.append("Lock subject identity with a Character LoRA or multi-angle reference anchor before rendering secondary cuts.")
    ls = metrics["lipsync_offset"]
    if ls.status in ("WARN", "BLOCK"):
        recs.append("Re-align speech track timing or run a dedicated 4K lip-sync pass to bring A/V offset within +/-80 ms.")
    uf = metrics["upscale_flicker"]
    if uf.status in ("WARN", "BLOCK"):
        recs.append("Switch from frame-by-frame image upscaling to a temporally coherent video upscaler (e.g., FlashVSR / SeedVR2).")
    pr = metrics["physical_realism"]
    if pr.status in ("WARN", "BLOCK"):
        recs.append("Enforce CFR output, >=720p framing, -14 LUFS / <=-1 dBTP audio headroom, and preserve natural material micro-contrast.")
    return recs


def evaluate_media(
    media_path: str | Path,
    *,
    reference_image_path: str | Path | None = None,
    thresholds: GateThresholds | None = None,
    model_tag: str = "",
    vocation_domain: str = "",
    character_embedder: EmbedderFn | None = None,
    character_backend: str = "cpu_perceptual_v1",
) -> MediaQcReport:
    """Run all 4 empirical QC metrics on a video file and return a structured MediaQcReport."""
    cfg = thresholds or GateThresholds()
    path = Path(media_path)
    stream = probe_stream(path)

    eval_fps = min(25.0, max(12.0, stream.fps if stream.fps > 0 else 24.0))
    frames = sample_rgb_frames(path, fps=eval_fps, size=(128, 128), max_frames=120)
    audio_rms = extract_audio_rms_envelope(path, bin_fps=eval_fps, max_bins=120) if stream.has_audio else []
    ref_img = load_reference_image(reference_image_path, size=(128, 128)) if reference_image_path else None

    # Sample up to 24 evenly spaced frames for cross-cut character drift
    step = max(1, len(frames) // 24)
    drift_frames = frames[::step] if frames else []

    m_drift = measure_character_drift(
        drift_frames,
        reference_image=ref_img,
        thresholds=cfg,
        embedder=character_embedder,
        backend_name=character_backend,
    )
    m_lipsync = measure_lipsync_offset(
        frames,
        audio_rms,
        bin_fps=eval_fps,
        has_audio=stream.has_audio,
        thresholds=cfg,
    )
    m_flicker = measure_upscale_flicker(frames, thresholds=cfg)
    m_realism = measure_physical_realism(frames, stream, thresholds=cfg)

    metrics = {
        "character_drift": m_drift,
        "lipsync_offset": m_lipsync,
        "upscale_flicker": m_flicker,
        "physical_realism": m_realism,
    }

    active_weight = 0.0
    weighted_sum = 0.0
    for key, result in metrics.items():
        if result.status == "SKIP":
            continue
        w = METRIC_WEIGHTS[key]
        active_weight += w
        weighted_sum += result.score * w

    overall_score = round(weighted_sum / active_weight, 1) if active_weight > 0 else 0.0
    statuses = [m.status for m in metrics.values() if m.status != "SKIP"]
    if "BLOCK" in statuses or overall_score < 65.0:
        verdict: GateVerdict = "BLOCK"
    elif "WARN" in statuses or overall_score < 82.0:
        verdict = "WARN"
    else:
        verdict = "PASS"

    defects = [d for m in metrics.values() for d in m.defects]
    return MediaQcReport(
        media_path=str(path),
        model_tag=model_tag,
        vocation_domain=vocation_domain,
        verdict=verdict,
        overall_score=overall_score,
        stream=stream,
        metrics=metrics,
        defects=defects,
        recommendations=_build_recommendations(metrics),
    )


def format_markdown_report(report: MediaQcReport) -> str:
    """Render a MediaQcReport as a clean publication-grade Markdown table."""
    lines = [
        f"# media-qc-gate Report — `{report.verdict}` ({report.overall_score:.1f}/100)",
        "",
        f"- **Media:** `{Path(report.media_path).name}`",
        f"- **Stream:** `{report.stream.width}x{report.stream.height}` · `{report.stream.fps:.2f} fps` "
        f"({'VFR' if report.stream.is_vfr else 'CFR'}) · `{report.stream.duration_sec:.2f}s`",
    ]
    if report.model_tag:
        lines.append(f"- **Model:** `{report.model_tag}`")
    if report.vocation_domain:
        lines.append(f"- **Vocation Domain:** `{report.vocation_domain}`")
    lines.extend(
        [
            "",
            "| Metric | Status | Score | Empirical Summary |",
            "|---|---|---:|---|",
        ]
    )
    for key, m in report.metrics.items():
        lines.append(f"| `{key}` | **{m.status}** | `{m.score:.1f}` | {m.summary} |")
    if report.defects:
        lines.extend(["", "## Defects", *[f"- `{d}`" for d in report.defects]])
    if report.recommendations:
        lines.extend(["", "## Recommendations", *[f"- {r}" for r in report.recommendations]])
    return "\n".join(lines) + "\n"
