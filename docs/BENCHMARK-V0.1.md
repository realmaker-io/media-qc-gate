# media-qc-gate v0.1 Empirical Benchmark Findings

> **Reproducible Suite Accuracy:** `6/6` (`100.0%`) · **Schema:** `media-qc-gate-benchmark/v0.1` · **Generated:** `2026-12-13T10:40:26Z`

## Motivation

Multi-model generative video pipelines routinely combine heterogeneous generators (subject LoRAs, image-to-video motion models, lip-sync dubbing models, and super-resolution upscalers). Subjective eyeballing fails at scale. `media-qc-gate` provides four deterministic, zero-hallucination empirical signals packaged as both a lightweight local Python CLI and a `fal.App` serverless GPU endpoint:

1. **Character Drift (`character_drift`):** Cross-cut cosine distance against a reference anchor (`cpu_perceptual_v1` locally; auto-upgrades to `gpu_openclip_vit_b32` on `fal.App`).
2. **Lip-Sync Temporal Offset (`lipsync_offset`):** Audio speech RMS envelope vs lower-face ROI motion cross-correlation across a `+/-500 ms` lag window.
3. **Upscale Temporal Flicker (`upscale_flicker`):** 2nd-order temporal luminance acceleration (`|Y[t] - 2Y[t-1] + Y[t-2]|`) plus high-frequency gradient jitter.
4. **Physical Vocation & Realism (`physical_realism`):** CFR/VFR cadence, resolution floor, EBU R128 loudness & true-peak clipping, blown/crushed exposure, motion teleportation, and micro-contrast sharpness.

## Controlled Ablation Results (v0.1)

| Case | Scenario | Expected | Actual | Score | Max Drift | Lip-Sync (ms) | Flicker Index | Realism | Time (ms) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `case_01_clean_talking` | Clean 720p CFR talking subject (0 ms sync) | `PASS` | **PASS** | `95.4` | `0.015` | `+41.7` | `0.0005` | `100.0` | `341` |
| `case_02_character_drift` | Mid-clip identity & wardrobe swap (no LoRA lock) | `BLOCK` | **BLOCK** | `69.8` | `0.420` | `+83.3` | `0.0010` | `100.0` | `378` |
| `case_03_lipsync_250ms` | Audio-visual lip-sync lag (+250 ms offset) | `BLOCK` | **BLOCK** | `78.9` | `0.015` | `+291.7` | `0.0005` | `100.0` | `305` |
| `case_04_upscale_flicker` | Frame-alternating upscale luminance flicker | `BLOCK` | **BLOCK** | `42.1` | `0.430` | `SKIP` | `0.3685` | `100.0` | `274` |
| `case_05_realism_plastic` | Low-res overexposed plastic-smeared clip (320x180) | `BLOCK` | **BLOCK** | `62.4` | `0.150` | `SKIP` | `0.0000` | `20.0` | `213` |
| `case_06_clean_broll_silent` | Clean 720p CFR silent workshop B-roll | `PASS` | **PASS** | `99.9` | `0.000` | `SKIP` | `0.0001` | `100.0` | `261` |

## Reproducing These Results

```bash
pip install -e .
python benchmarks/run_v01_benchmark.py --out benchmarks/v01_results.json --markdown docs/BENCHMARK-V0.1.md
```

## Roadmap for Serverless GPU Scale (`fal.App`)

- Expand from synthetic physics ablations to a 100-clip open-license multi-model benchmark across real-world vocations (precision craft, culinary, architecture, laboratory science, field engineering).
- Pair `gpu_openclip_vit_b32` + ArcFace identity embeddings and SyncNet-class lip landmarks on `fal.App` L4/A10G serverless containers.
- Publish reproducible per-model failure-mode scorecards on [rootknow.com/research](https://rootknow.com/research).
