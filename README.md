# media-qc-gate

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)

**Open-source empirical quality-control benchmark and `fal.App` serverless GPU gate for multi-model AI video pipelines.**

Built by [RootKnow Global Inc.](https://rootknow.com/research) for reproducible, zero-eyeballing evaluation of generative video outputs across real-world vocations, professions, and multi-shot storytelling.

---

## Why `media-qc-gate`?

Production AI video workflows chain separate models together: identity LoRAs, image-to-video motion engines (e.g., Kling, Seedance, MiniMax), audio lip-sync models, and temporal upscalers (e.g., FlashVSR, SeedVR2). Manual spot-checking breaks down past a handful of shots.

`media-qc-gate` replaces subjective review with **four deterministic empirical checks** packaged as:
1. A lightweight **Python CLI & SDK** (`Pillow` + `Pydantic` + `FFmpeg`, zero mandatory GPU install),
2. A reproducible **`fal.App` serverless GPU adapter** (`src/media_qc_gate/fal_app.py`) that auto-upgrades character embeddings to OpenCLIP ViT-B-32 on GPU containers, and
3. A **self-contained v0.1 empirical ablation benchmark** (`benchmarks/run_v01_benchmark.py`).

## Four Empirical Metrics

| Metric | What It Measures | Local CPU Backend | `fal.App` GPU Backend | Default Gate |
|---|---|---|---|---|
| `character_drift` | Multi-cut / cross-angle subject & wardrobe identity drift against an anchor frame | Spatial HSV + centered RGB grid + Sobel edge cosine distance | OpenCLIP `ViT-B-32` normalized image cosine distance | `PASS <= 0.18` · `BLOCK > 0.30` |
| `lipsync_offset` | Audio-visual lip-sync temporal offset (`+/-500 ms` lag scan) between speech RMS energy and mouth-ROI motion | FFmpeg 16 kHz PCM RMS vs lower-face luminance motion cross-correlation | Same deterministic signal + optional landmark ROI | `PASS <= 80 ms` · `BLOCK > 150 ms` (`SKIP` on silent B-roll) |
| `upscale_flicker` | Frame-to-frame temporal luminance strobing (`\|Y[t]-2Y[t-1]+Y[t-2]\|`) & high-frequency texture shimmering | 2nd-order luma derivative + spatial gradient jitter | Same deterministic signal | `PASS <= 0.018` · `BLOCK > 0.040` |
| `physical_realism` | Resolution floor, CFR vs VFR cadence, EBU R128 loudness & true-peak headroom, exposure clipping, teleport jumps & micro-contrast sharpness | `ffprobe` + `ebur128` + pixel physics | Same deterministic signal | `PASS >= 85` & `0` critical defects |

## Quickstart (Local CLI)

Requires Python 3.10+ and `ffmpeg` / `ffprobe` on `PATH`.

```bash
git clone https://github.com/realmaker-io/media-qc-gate.git
cd media-qc-gate
pip install -e ".[dev]"

# Evaluate a single generated clip (JSON stdout; exits 0 on PASS, 2 on BLOCK)
media-qc-gate evaluate path/to/clip.mp4 --reference anchor.png --model kling-4.0 --format markdown

# Rank multiple candidate models empirically side-by-side
media-qc-gate compare kling_cut.mp4 seedance_cut.mp4 minimax_cut.mp4 --reference anchor.png
```

## Serverless GPU Deployment (`fal.App`)

Deploy `/evaluate` and `/compare` directly to `fal.ai` serverless L4 GPUs:

```bash
pip install -e ".[fal]"
fal deploy src/media_qc_gate/fal_app.py::MediaQcGateApp
```

Call the deployed endpoint via `fal_client` (see [`examples/fal_client_example.py`](examples/fal_client_example.py)):

```python
import fal_client

report = fal_client.subscribe(
    "realmaker-io/media-qc-gate/evaluate",
    arguments={
        "video_url": "https://example.com/sample-vocation-cut.mp4",
        "model_tag": "kling-4.0-elements",
        "vocation_domain": "precision_horology",
    },
)
```

## v0.1 Empirical Benchmark Summary (`6/6` · `100.0%`)

Reproduce directly on any machine with `python benchmarks/run_v01_benchmark.py`:

| Case | Scenario | Expected | Actual | Score | Max Drift | Lip-Sync (ms) | Flicker | Realism |
|---|---|---|---|---:|---:|---:|---:|---:|
| `case_01_clean_talking` | Clean 720p CFR talking subject (0 ms sync) | `PASS` | **PASS** | `95.4` | `0.015` | `+41.7` | `0.0005` | `100.0` |
| `case_02_character_drift` | Mid-clip identity & wardrobe swap | `BLOCK` | **BLOCK** | `69.8` | `0.420` | `+83.3` | `0.0010` | `100.0` |
| `case_03_lipsync_250ms` | Audio-visual lip-sync lag (+250 ms) | `BLOCK` | **BLOCK** | `78.9` | `0.015` | `+291.7` | `0.0005` | `100.0` |
| `case_04_upscale_flicker` | Frame-alternating upscale luminance flicker | `BLOCK` | **BLOCK** | `42.1` | `0.430` | `SKIP` | `0.3685` | `100.0` |
| `case_05_realism_plastic` | Low-res overexposed plastic-smeared clip | `BLOCK` | **BLOCK** | `62.4` | `0.150` | `SKIP` | `0.0000` | `20.0` |
| `case_06_clean_broll_silent` | Clean 720p CFR silent workshop B-roll | `PASS` | **PASS** | `99.9` | `0.000` | `SKIP` | `0.0001` | `100.0` |

Full findings and raw JSON outputs live in [`docs/BENCHMARK-V0.1.md`](docs/BENCHMARK-V0.1.md) and [`benchmarks/v01_results.json`](benchmarks/v01_results.json).

## License

Licensed under the [Apache License 2.0](LICENSE). Copyright 2026 RootKnow Global Inc.
