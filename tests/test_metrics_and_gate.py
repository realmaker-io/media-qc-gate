"""End-to-end empirical tests for all 4 media-qc-gate metrics and gate orchestration."""

from __future__ import annotations

import sys
from pathlib import Path

from media_qc_gate import evaluate_media, format_markdown_report
from media_qc_gate.models import GateThresholds

BENCH_DIR = Path(__file__).resolve().parent.parent / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from run_v01_benchmark import synthesize_case_video  # noqa: E402


def test_clean_talking_clip_passes_all_four_metrics(tmp_path: Path) -> None:
    clip = synthesize_case_video(tmp_path / "clean_talking.mp4", width=1280, height=720, with_audio=True)
    report = evaluate_media(clip, model_tag="clean-baseline", vocation_domain="precision_horology")

    assert report.verdict == "PASS", report.defects
    assert report.overall_score >= 85.0
    assert report.metrics["character_drift"].status == "PASS"
    assert report.metrics["lipsync_offset"].status == "PASS"
    assert abs(float(report.metrics["lipsync_offset"].measurements["offset_ms"])) <= 80.0
    assert report.metrics["upscale_flicker"].status == "PASS"
    assert report.metrics["physical_realism"].status == "PASS"
    md = format_markdown_report(report)
    assert "PASS" in md and "character_drift" in md


def test_character_drift_blocks_mid_clip_identity_swap(tmp_path: Path) -> None:
    clip = synthesize_case_video(
        tmp_path / "drift.mp4", width=1280, height=720, with_audio=True, character_swap_at_sec=1.5
    )
    report = evaluate_media(clip)
    assert report.metrics["character_drift"].status == "BLOCK"
    assert report.verdict == "BLOCK"
    assert any("character_drift" in d for d in report.defects)


def test_lipsync_offset_detects_250ms_desync(tmp_path: Path) -> None:
    clip = synthesize_case_video(
        tmp_path / "desync.mp4", width=1280, height=720, with_audio=True, lipsync_delay_sec=0.25
    )
    report = evaluate_media(clip)
    ls = report.metrics["lipsync_offset"]
    assert ls.status == "BLOCK"
    assert report.verdict == "BLOCK"
    offset = float(ls.measurements["offset_ms"])
    assert 160.0 <= offset <= 350.0, f"expected ~+250ms lag, measured {offset}ms"


def test_upscale_flicker_catches_alternating_strobing(tmp_path: Path) -> None:
    clip = synthesize_case_video(
        tmp_path / "flicker.mp4", width=1280, height=720, with_audio=False, flicker_amplitude=36
    )
    report = evaluate_media(clip)
    assert report.metrics["upscale_flicker"].status == "BLOCK"
    assert report.verdict == "BLOCK"
    assert report.metrics["lipsync_offset"].status == "SKIP"


def test_physical_realism_catches_overexposed_lowres_smeared_clip(tmp_path: Path) -> None:
    clip = synthesize_case_video(
        tmp_path / "bad_realism.mp4",
        width=320,
        height=180,
        with_audio=False,
        overexposed=True,
        smeared=True,
    )
    report = evaluate_media(clip, thresholds=GateThresholds(min_short_edge_px=480))
    pr = report.metrics["physical_realism"]
    assert pr.status == "BLOCK"
    assert any("low_resolution" in d for d in pr.defects)
    assert any("blown_white_clipping" in d for d in pr.defects)
    assert any("plastic_smeared_texture" in d for d in pr.defects)
