"""Reproducible v0.1 empirical benchmark suite for media-qc-gate.

Generates 6 physics-controlled MP4 test clips deterministically using Pillow + FFmpeg
(zero copyrighted assets, zero network dependencies), evaluates each clip through all 4
metrics, and exports JSON + Markdown findings ready for research publication.
"""

from __future__ import annotations

import argparse
import math
import struct
import subprocess
import tempfile
import time
import wave
from pathlib import Path

from PIL import Image, ImageDraw

from media_qc_gate.gate import evaluate_media
from media_qc_gate.models import BenchmarkCaseResult, BenchmarkSummary, GateVerdict
from media_qc_gate.probe import ffmpeg_bin


def _speech_envelope(t: float) -> float:
    """Three crisp speech-like syllables centered at 0.5s, 1.4s, and 2.3s."""
    env = 0.0
    for center in (0.50, 1.40, 2.30):
        env += math.exp(-((t - center) / 0.14) ** 2)
    return min(1.0, env)


def _write_speech_wav(path: Path, duration_sec: float = 3.0, sample_rate: int = 16000) -> Path:
    total = int(duration_sec * sample_rate)
    samples = bytearray()
    for i in range(total):
        t = i / sample_rate
        env = _speech_envelope(t)
        tone = 0.55 * math.sin(2.0 * math.pi * 210.0 * t) + 0.30 * math.sin(2.0 * math.pi * 430.0 * t)
        val = int(max(-32000, min(32000, env * tone * 14000.0)))
        samples.extend(struct.pack("<h", val))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(samples))
    return path


def _draw_textured_subject_frame(
    *,
    width: int,
    height: int,
    mouth_open: float,
    alt_character: bool = False,
    flicker_delta: int = 0,
    overexposed: bool = False,
    smeared: bool = False,
) -> Image.Image:
    if overexposed:
        bg = (254, 254, 254)
    else:
        base = max(15, min(235, 38 + flicker_delta))
        bg = (base, base + 4, base + 10)
    im = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(im)

    if not smeared:
        # Crisp workshop grid & architectural texture lines (natural micro-contrast)
        step = max(22, width // 22)
        line_c = (240, 240, 240) if overexposed else (max(25, min(245, 92 + flicker_delta)), 98, 110)
        for x in range(0, width, step):
            draw.line([(x, 0), (x, height)], fill=line_c, width=3)
        for y in range(0, height, step):
            draw.line([(0, y), (width, y)], fill=line_c, width=3)

    cx, cy = width // 2, height // 2
    if alt_character:
        torso_color = (18, 175, 165)
        head_color = (70, 95, 225)
        accent_color = (245, 220, 40)
    else:
        torso_color = (max(20, min(245, 152 + flicker_delta)), 42, 46)
        head_color = (max(20, min(245, 214 + flicker_delta)), 176, 146)
        accent_color = (28, 36, 48)

    if overexposed:
        torso_color = (253, 253, 253)
        head_color = (254, 254, 254)
        accent_color = (252, 252, 252)

    # Torso / wardrobe block
    draw.rectangle(
        [int(cx - width * 0.22), int(cy + height * 0.08), int(cx + width * 0.22), int(height * 0.92)],
        fill=torso_color,
        outline=accent_color,
        width=3,
    )
    # Head oval
    draw.ellipse(
        [int(cx - width * 0.13), int(cy - height * 0.28), int(cx + width * 0.13), int(cy + height * 0.12)],
        fill=head_color,
        outline=accent_color,
        width=3,
    )
    # Eyes + workshop tool badge for realistic structural edges
    if not smeared:
        draw.ellipse([int(cx - width * 0.06), int(cy - height * 0.14), int(cx - width * 0.03), int(cy - height * 0.09)], fill=accent_color)
        draw.ellipse([int(cx + width * 0.03), int(cy - height * 0.14), int(cx + width * 0.06), int(cy - height * 0.09)], fill=accent_color)
        draw.rectangle([int(cx + width * 0.06), int(cy + height * 0.20), int(cx + width * 0.16), int(cy + height * 0.30)], fill=accent_color)

    # Lower-face / mouth ROI opening driven by mouth_open (0..1)
    mouth_h = int(4 + mouth_open * (height * 0.095))
    mouth_w = int(width * (0.045 + 0.04 * mouth_open))
    my = int(cy + height * 0.02)
    mouth_fill = (252, 252, 252) if overexposed else (20, 14, 18)
    draw.rectangle([cx - mouth_w, my - mouth_h // 2, cx + mouth_w, my + mouth_h // 2], fill=mouth_fill)
    return im


def synthesize_case_video(
    out_mp4: Path,
    *,
    width: int = 854,
    height: int = 480,
    fps: int = 24,
    duration_sec: float = 3.0,
    with_audio: bool = True,
    lipsync_delay_sec: float = 0.0,
    character_swap_at_sec: float | None = None,
    flicker_amplitude: int = 0,
    overexposed: bool = False,
    smeared: bool = False,
) -> Path:
    """Render a deterministic MP4 clip via FFmpeg from exact frame-level physics."""
    total_frames = int(fps * duration_sec)
    raw_frames = bytearray()
    for i in range(total_frames):
        t = i / fps
        m_open = _speech_envelope(t - lipsync_delay_sec) if with_audio else 0.05 * (1.0 + math.sin(2.0 * math.pi * 0.5 * t))
        alt = bool(character_swap_at_sec is not None and t >= character_swap_at_sec)
        flick = (flicker_amplitude if i % 2 == 0 else -flicker_amplitude) if flicker_amplitude else 0
        im = _draw_textured_subject_frame(
            width=width,
            height=height,
            mouth_open=m_open,
            alt_character=alt,
            flicker_delta=flick,
            overexposed=overexposed,
            smeared=smeared,
        )
        raw_frames.extend(im.tobytes())

    with tempfile.TemporaryDirectory(prefix="mqg-synth-") as tmp:
        tmp_dir = Path(tmp)
        raw_path = tmp_dir / "frames.rgb"
        raw_path.write_bytes(bytes(raw_frames))
        cmd = [
            ffmpeg_bin(),
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            str(raw_path),
        ]
        if with_audio:
            wav_path = _write_speech_wav(tmp_dir / "speech.wav", duration_sec=duration_sec)
            cmd.extend(["-i", str(wav_path), "-c:a", "aac", "-b:a", "128k"])
        cmd.extend(["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-shortest", str(out_mp4)])
        subprocess.run(cmd, check=True, timeout=60)
    return out_mp4


def run_benchmark(work_dir: Path | None = None) -> BenchmarkSummary:
    """Execute all 6 reproducible v0.1 benchmark scenarios and aggregate accuracy."""
    specs: list[tuple[str, str, GateVerdict, dict[str, object]]] = [
        ("case_01_clean_talking", "Clean 720p CFR talking subject (0 ms sync)", "PASS", {"width": 1280, "height": 720, "with_audio": True}),
        ("case_02_character_drift", "Mid-clip identity & wardrobe swap (no LoRA lock)", "BLOCK", {"width": 1280, "height": 720, "with_audio": True, "character_swap_at_sec": 1.5}),
        ("case_03_lipsync_250ms", "Audio-visual lip-sync lag (+250 ms offset)", "BLOCK", {"width": 1280, "height": 720, "with_audio": True, "lipsync_delay_sec": 0.25}),
        ("case_04_upscale_flicker", "Frame-alternating upscale luminance flicker", "BLOCK", {"width": 1280, "height": 720, "with_audio": False, "flicker_amplitude": 36}),
        ("case_05_realism_plastic", "Low-res overexposed plastic-smeared clip (320x180)", "BLOCK", {"width": 320, "height": 180, "with_audio": False, "overexposed": True, "smeared": True}),
        ("case_06_clean_broll_silent", "Clean 720p CFR silent workshop B-roll", "PASS", {"width": 1280, "height": 720, "with_audio": False}),
    ]

    with tempfile.TemporaryDirectory(prefix="mqg-bench-") as tmp:
        root = work_dir or Path(tmp)
        root.mkdir(parents=True, exist_ok=True)
        rows: list[BenchmarkCaseResult] = []
        for case_id, label, expected, kwargs in specs:
            clip_path = root / f"{case_id}.mp4"
            synthesize_case_video(clip_path, **kwargs)  # type: ignore[arg-type]
            t0 = time.perf_counter()
            report = evaluate_media(clip_path, model_tag=case_id, vocation_domain="precision_craft")
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            rows.append(
                BenchmarkCaseResult(
                    case_id=case_id,
                    label=label,
                    expected_verdict=expected,
                    actual_verdict=report.verdict,
                    matched_expectation=(report.verdict == expected),
                    overall_score=report.overall_score,
                    character_drift_max=report.metrics["character_drift"].measurements.get("max_drift"),
                    lipsync_offset_ms=report.metrics["lipsync_offset"].measurements.get("offset_ms"),
                    flicker_index=report.metrics["upscale_flicker"].measurements.get("flicker_index"),
                    realism_score=report.metrics["physical_realism"].score,
                    elapsed_ms=elapsed_ms,
                    defects=report.defects,
                )
            )

    matched = sum(1 for r in rows if r.matched_expectation)
    return BenchmarkSummary(
        total_cases=len(rows),
        matched_cases=matched,
        accuracy_pct=round((matched / max(1, len(rows))) * 100.0, 1),
        cases=rows,
    )


def render_benchmark_markdown(summary: BenchmarkSummary) -> str:
    lines = [
        "# media-qc-gate v0.1 Empirical Benchmark Findings",
        "",
        f"> **Reproducible Suite Accuracy:** `{summary.matched_cases}/{summary.total_cases}` (`{summary.accuracy_pct:.1f}%`) · "
        f"**Schema:** `{summary.schema_version}` · **Generated:** `{summary.generated_at_utc}`",
        "",
        "## Motivation",
        "",
        "Multi-model generative video pipelines routinely combine heterogeneous generators (subject LoRAs, image-to-video motion models, lip-sync dubbing models, and super-resolution upscalers). Subjective eyeballing fails at scale. `media-qc-gate` provides four deterministic, zero-hallucination empirical signals packaged as both a lightweight local Python CLI and a `fal.App` serverless GPU endpoint:",
        "",
        "1. **Character Drift (`character_drift`):** Cross-cut cosine distance against a reference anchor (`cpu_perceptual_v1` locally; auto-upgrades to `gpu_openclip_vit_b32` on `fal.App`).",
        "2. **Lip-Sync Temporal Offset (`lipsync_offset`):** Audio speech RMS envelope vs lower-face ROI motion cross-correlation across a `+/-500 ms` lag window.",
        "3. **Upscale Temporal Flicker (`upscale_flicker`):** 2nd-order temporal luminance acceleration (`|Y[t] - 2Y[t-1] + Y[t-2]|`) plus high-frequency gradient jitter.",
        "4. **Physical Vocation & Realism (`physical_realism`):** CFR/VFR cadence, resolution floor, EBU R128 loudness & true-peak clipping, blown/crushed exposure, motion teleportation, and micro-contrast sharpness.",
        "",
        "## Controlled Ablation Results (v0.1)",
        "",
        "| Case | Scenario | Expected | Actual | Score | Max Drift | Lip-Sync (ms) | Flicker Index | Realism | Time (ms) |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for c in summary.cases:
        drift_s = f"{c.character_drift_max:.3f}" if c.character_drift_max is not None else "n/a"
        sync_s = f"{c.lipsync_offset_ms:+.1f}" if c.lipsync_offset_ms is not None else "SKIP"
        flick_s = f"{c.flicker_index:.4f}" if c.flicker_index is not None else "n/a"
        real_s = f"{c.realism_score:.1f}" if c.realism_score is not None else "n/a"
        lines.append(
            f"| `{c.case_id}` | {c.label} | `{c.expected_verdict}` | **{c.actual_verdict}** | "
            f"`{c.overall_score:.1f}` | `{drift_s}` | `{sync_s}` | `{flick_s}` | `{real_s}` | `{c.elapsed_ms:.0f}` |"
        )
    lines.extend(
        [
            "",
            "## Reproducing These Results",
            "",
            "```bash",
            "pip install -e .",
            "python benchmarks/run_v01_benchmark.py --out benchmarks/v01_results.json --markdown docs/BENCHMARK-V0.1.md",
            "```",
            "",
            "## Roadmap for Serverless GPU Scale (`fal.App`)",
            "",
            "- Expand from synthetic physics ablations to a 100-clip open-license multi-model benchmark across real-world vocations (precision craft, culinary, architecture, laboratory science, field engineering).",
            "- Pair `gpu_openclip_vit_b32` + ArcFace identity embeddings and SyncNet-class lip landmarks on `fal.App` L4/A10G serverless containers.",
            "- Publish reproducible per-model failure-mode scorecards on [rootknow.com/research](https://rootknow.com/research).",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the reproducible media-qc-gate v0.1 benchmark.")
    parser.add_argument("--out", default="benchmarks/v01_results.json", help="JSON summary output path.")
    parser.add_argument("--markdown", default="docs/BENCHMARK-V0.1.md", help="Markdown findings output path.")
    args = parser.parse_args()

    summary = run_benchmark()
    out_json = Path(args.out)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")

    out_md = Path(args.markdown)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_benchmark_markdown(summary), encoding="utf-8")

    print(
        f"Benchmark v0.1 complete: {summary.matched_cases}/{summary.total_cases} "
        f"({summary.accuracy_pct:.1f}%) -> {out_json}, {out_md}"
    )
    if summary.matched_cases != summary.total_cases:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
