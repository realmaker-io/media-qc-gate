"""Tests for CLI entrypoints, exit codes, and fal.App serverless adapter contract."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from media_qc_gate.cli import main as cli_main
from media_qc_gate.fal_app import (
    CompareClipsInput,
    EvaluateClipInput,
    _download_https,
    run_compare_request,
)

BENCH_DIR = Path(__file__).resolve().parent.parent / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from run_v01_benchmark import synthesize_case_video  # noqa: E402


def test_cli_evaluate_exit_codes_and_outputs(tmp_path: Path) -> None:
    clean = synthesize_case_video(tmp_path / "clean.mp4", width=1280, height=720, with_audio=False)
    bad = synthesize_case_video(tmp_path / "bad.mp4", width=1280, height=720, with_audio=False, flicker_amplitude=36)

    out_json = tmp_path / "clean.json"
    rc_pass = cli_main(["evaluate", str(clean), "--model", "model-a", "--out", str(out_json)])
    assert rc_pass == 0
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["verdict"] == "PASS"
    assert parsed["model_tag"] == "model-a"

    out_md = tmp_path / "bad.md"
    rc_block = cli_main(["evaluate", str(bad), "--format", "markdown", "--out", str(out_md)])
    assert rc_block == 2
    assert "BLOCK" in out_md.read_text(encoding="utf-8")

    cmp_out = tmp_path / "compare.json"
    rc_cmp = cli_main(["compare", str(bad), str(clean), "--out", str(cmp_out)])
    assert rc_cmp == 0
    cmp_data = json.loads(cmp_out.read_text(encoding="utf-8"))
    assert cmp_data["winner"] == "clean"


def test_fal_app_rejects_non_https_urls(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="https://"):
        _download_https("file:///etc/passwd", tmp_path / "x.mp4")
    with pytest.raises(ValueError, match="https://"):
        _download_https("http://127.0.0.1:8080/internal.mp4", tmp_path / "x.mp4")


def test_fal_app_compare_ranks_clean_above_drifted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clean = synthesize_case_video(tmp_path / "c.mp4", width=1280, height=720, with_audio=False)
    drifted = synthesize_case_video(
        tmp_path / "d.mp4", width=1280, height=720, with_audio=False, character_swap_at_sec=1.5
    )

    url_map = {
        "https://cdn.example.org/clean.mp4": clean,
        "https://cdn.example.org/drifted.mp4": drifted,
    }

    def fake_download(url: str, dest: Path, max_bytes: int = 0) -> Path:
        dest.write_bytes(url_map[url].read_bytes())
        return dest

    monkeypatch.setattr("media_qc_gate.fal_app._download_https", fake_download)
    payload = CompareClipsInput(
        clips=[
            EvaluateClipInput(video_url="https://cdn.example.org/drifted.mp4", model_tag="candidate-drifted"),
            EvaluateClipInput(video_url="https://cdn.example.org/clean.mp4", model_tag="candidate-clean"),
        ]
    )
    res = run_compare_request(payload)
    assert res.winner_model_tag == "candidate-clean"
    assert res.reports[0].verdict == "PASS"
    assert res.reports[1].verdict == "BLOCK"
