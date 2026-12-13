"""Deterministic FFmpeg / FFprobe media extraction utilities (zero temp files on disk)."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
import subprocess
from pathlib import Path

from PIL import Image

from media_qc_gate.models import StreamMetadata


def _find_binary(name: str, env_var: str) -> str:
    explicit = os.environ.get(env_var, "").strip()
    if explicit and Path(explicit).is_file():
        return explicit
    found = shutil.which(name)
    if found:
        return found
    for candidate in (
        Path.home() / ".local" / "bin" / name,
        Path("/opt/homebrew/bin") / name,
        Path("/usr/local/bin") / name,
        Path("/usr/bin") / name,
    ):
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(f"Required binary '{name}' not found on PATH (set {env_var}).")


def ffmpeg_bin() -> str:
    return _find_binary("ffmpeg", "FFMPEG_BIN")


def ffprobe_bin() -> str:
    return _find_binary("ffprobe", "FFPROBE_BIN")


def _parse_ratio(raw: str | None) -> float:
    if not raw or raw == "0/0":
        return 0.0
    if "/" in raw:
        num, den = raw.split("/", 1)
        try:
            d = float(den)
            return float(num) / d if d > 0 else 0.0
        except ValueError:
            return 0.0
    try:
        return float(raw)
    except ValueError:
        return 0.0


def _measure_loudness(media_path: Path) -> tuple[float | None, float | None]:
    cmd = [
        ffmpeg_bin(),
        "-hide_banner",
        "-nostats",
        "-i",
        str(media_path),
        "-af",
        "ebur128=peak=true",
        "-f",
        "null",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=45, check=False)
    stderr = res.stderr or ""
    lufs_matches = re.findall(r"\bI:\s*(-?\d+(?:\.\d+)?)\s*LUFS", stderr)
    peak_matches = re.findall(r"\bPeak:\s*(-?\d+(?:\.\d+)?)\s*dBFS", stderr)
    lufs = float(lufs_matches[-1]) if lufs_matches else None
    peak = float(peak_matches[-1]) if peak_matches else None
    return lufs, peak


def probe_stream(media_path: str | Path) -> StreamMetadata:
    """Inspect video/audio container cadence, resolution, codecs, and EBU R128 loudness."""
    path = Path(media_path)
    if not path.is_file():
        raise FileNotFoundError(f"Media file not found: {path}")
    cmd = [
        ffprobe_bin(),
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=True)
    data = json.loads(res.stdout or "{}")
    streams = data.get("streams") or []
    fmt = data.get("format") or {}

    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    width = int(vstream.get("width") or 0) if vstream else 0
    height = int(vstream.get("height") or 0) if vstream else 0
    r_fps = _parse_ratio(vstream.get("r_frame_rate")) if vstream else 0.0
    avg_fps = _parse_ratio(vstream.get("avg_frame_rate")) if vstream else 0.0
    duration = float(fmt.get("duration") or (vstream.get("duration") if vstream else 0.0) or 0.0)
    is_vfr = bool(r_fps > 0 and avg_fps > 0 and abs(r_fps - avg_fps) / r_fps > 0.05)

    has_audio = astream is not None
    lufs, peak = _measure_loudness(path) if has_audio else (None, None)

    return StreamMetadata(
        width=width,
        height=height,
        duration_sec=round(duration, 3),
        fps=round(r_fps, 3),
        avg_fps=round(avg_fps, 3),
        is_vfr=is_vfr,
        video_codec=str(vstream.get("codec_name") or "") if vstream else "",
        audio_codec=str(astream.get("codec_name") or "") if astream else "",
        has_audio=has_audio,
        integrated_lufs=round(lufs, 2) if lufs is not None else None,
        true_peak_dbtp=round(peak, 2) if peak is not None else None,
    )


def sample_rgb_frames(
    media_path: str | Path,
    *,
    fps: float = 12.0,
    size: tuple[int, int] = (128, 128),
    max_frames: int = 120,
) -> list[Image.Image]:
    """Decode scaled RGB24 frames directly from FFmpeg stdout pipe into Pillow Images."""
    w, h = size
    vf = f"fps={fps:.4f},scale={w}:{h}:flags=bilinear"
    cmd = [
        ffmpeg_bin(),
        "-hide_banner",
        "-v",
        "error",
        "-i",
        str(media_path),
        "-vf",
        vf,
        "-frames:v",
        str(max_frames),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, timeout=60, check=True)
    raw = res.stdout
    frame_bytes = w * h * 3
    if not raw or len(raw) < frame_bytes:
        return []
    count = min(max_frames, len(raw) // frame_bytes)
    return [
        Image.frombytes("RGB", (w, h), raw[i * frame_bytes : (i + 1) * frame_bytes])
        for i in range(count)
    ]


def extract_audio_rms_envelope(
    media_path: str | Path,
    *,
    sample_rate: int = 16000,
    bin_fps: float = 25.0,
    max_bins: int = 300,
) -> list[float]:
    """Extract mono 16-bit PCM via FFmpeg and compute frame-aligned RMS energy bins."""
    cmd = [
        ffmpeg_bin(),
        "-hide_banner",
        "-v",
        "error",
        "-i",
        str(media_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "s16le",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, timeout=45, check=False)
    if res.returncode != 0 or len(res.stdout) < 4:
        return []
    raw = res.stdout
    total_samples = len(raw) // 2
    samples = struct.unpack(f"<{total_samples}h", raw[: total_samples * 2])
    bin_len = max(1, int(round(sample_rate / bin_fps)))
    bins: list[float] = []
    for start in range(0, total_samples, bin_len):
        if len(bins) >= max_bins:
            break
        chunk = samples[start : start + bin_len]
        if not chunk:
            break
        mean_sq = sum(s * s for s in chunk) / len(chunk)
        bins.append(math.sqrt(mean_sq) / 32768.0)
    return bins


def load_reference_image(image_path: str | Path, size: tuple[int, int] = (128, 128)) -> Image.Image:
    """Load an anchor reference image cleanly into RGB at the target evaluation resolution."""
    with Image.open(image_path) as im:
        return im.convert("RGB").resize(size, Image.Resampling.BILINEAR)
