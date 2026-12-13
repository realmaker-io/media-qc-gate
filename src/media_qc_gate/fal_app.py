"""Reproducible `fal.App` serverless GPU adapter for media-qc-gate.

Deploy directly to fal serverless GPUs:
    fal deploy src/media_qc_gate/fal_app.py::MediaQcGateApp

When deployed on GPU machines with `torch` and `open_clip` installed, Character Drift
automatically upgrades from `cpu_perceptual_v1` to `gpu_openclip_vit_b32` while keeping
the exact same MediaQcReport v0.1 JSON schema.
"""

from __future__ import annotations

import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image
from pydantic import BaseModel, Field

from media_qc_gate.gate import evaluate_media
from media_qc_gate.metrics.character_drift import EmbedderFn
from media_qc_gate.models import GateThresholds, MediaQcReport


class EvaluateClipInput(BaseModel):
    """Input schema for single-clip serverless QC evaluation."""

    video_url: str = Field(..., description="Public HTTPS URL of the generated video clip to evaluate.")
    reference_image_url: str | None = Field(
        default=None,
        description="Optional HTTPS URL of the canonical character/subject reference frame.",
    )
    model_tag: str = Field(default="", description="Generator label (e.g., kling-4.0, seedance-2.5, minimax-h3).")
    vocation_domain: str = Field(default="", description="Real-world vocation domain under evaluation.")
    thresholds: GateThresholds | None = Field(default=None, description="Optional custom pass/warn/block thresholds.")


class CompareClipsInput(BaseModel):
    """Input schema for side-by-side multi-model tournament evaluation on fal.App."""

    clips: list[EvaluateClipInput] = Field(..., min_length=1, max_length=12)


class CompareClipsOutput(BaseModel):
    """Ranked multi-model comparison output."""

    winner_model_tag: str
    winner_score: float
    reports: list[MediaQcReport]


def _download_https(url: str, dest: Path, max_bytes: int = 250 * 1024 * 1024) -> Path:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"Only public https:// URLs are permitted (got {url!r}).")
    req = urllib.request.Request(url, headers={"User-Agent": "media-qc-gate/0.1.0"})
    written = 0
    with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            written += len(chunk)
            if written > max_bytes:
                raise ValueError(f"Download exceeds {max_bytes} byte safety ceiling.")
            out.write(chunk)
    return dest


def _try_build_openclip_embedder() -> tuple[EmbedderFn | None, str]:
    """Load GPU OpenCLIP ViT-B-32 embedder when running inside a fal GPU container."""
    try:
        import open_clip  # type: ignore[import-not-found]
        import torch  # type: ignore[import-not-found]
    except Exception:
        return None, "cpu_perceptual_v1"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    model = model.to(device).eval()

    def _embed(img: Image.Image) -> list[float]:
        with torch.no_grad():
            tensor = preprocess(img).unsqueeze(0).to(device)
            feats = model.encode_image(tensor)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            return [float(x) for x in feats[0].detach().cpu().tolist()]

    return _embed, f"{device}_openclip_vit_b32"


def run_evaluate_request(
    payload: EvaluateClipInput,
    *,
    embedder: EmbedderFn | None = None,
    backend_name: str = "cpu_perceptual_v1",
) -> MediaQcReport:
    """Framework-agnostic handler used by both `fal.App` and local unit tests."""
    with tempfile.TemporaryDirectory(prefix="media-qc-fal-") as tmp:
        tmp_dir = Path(tmp)
        vid_path = _download_https(payload.video_url, tmp_dir / "clip.mp4")
        ref_path = (
            _download_https(payload.reference_image_url, tmp_dir / "ref.png")
            if payload.reference_image_url
            else None
        )
        return evaluate_media(
            vid_path,
            reference_image_path=ref_path,
            thresholds=payload.thresholds,
            model_tag=payload.model_tag,
            vocation_domain=payload.vocation_domain,
            character_embedder=embedder,
            character_backend=backend_name,
        )


def run_compare_request(
    payload: CompareClipsInput,
    *,
    embedder: EmbedderFn | None = None,
    backend_name: str = "cpu_perceptual_v1",
) -> CompareClipsOutput:
    """Evaluate a batch of candidate model clips and rank them empirically."""
    reports = [
        run_evaluate_request(item, embedder=embedder, backend_name=backend_name)
        for item in payload.clips
    ]
    ranked = sorted(reports, key=lambda r: (r.verdict == "PASS", r.overall_score), reverse=True)
    best = ranked[0]
    return CompareClipsOutput(
        winner_model_tag=best.model_tag or Path(best.media_path).name,
        winner_score=best.overall_score,
        reports=ranked,
    )


try:
    import fal  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - local CPU mode without fal SDK installed
    fal = None


if fal is not None:  # pragma: no cover - deployed directly on fal serverless GPUs

    class MediaQcGateApp(fal.App, keep_alive=120, min_concurrency=0, max_concurrency=4):  # type: ignore[misc]
        """Serverless GPU quality-control gate for multi-model AI video benchmarks."""

        machine_type = "GPU-L4"
        requirements = [
            "Pillow>=10.0.0",
            "pydantic>=2.0.0",
            "numpy>=1.26.0",
            "torch>=2.2.0",
            "open-clip-torch>=2.24.0",
        ]

        def setup(self) -> None:
            self._embedder, self._backend = _try_build_openclip_embedder()

        @fal.endpoint("/evaluate")
        def evaluate(self, payload: EvaluateClipInput) -> dict[str, Any]:
            report = run_evaluate_request(payload, embedder=self._embedder, backend_name=self._backend)
            return report.model_dump()

        @fal.endpoint("/compare")
        def compare(self, payload: CompareClipsInput) -> dict[str, Any]:
            result = run_compare_request(payload, embedder=self._embedder, backend_name=self._backend)
            return result.model_dump()
