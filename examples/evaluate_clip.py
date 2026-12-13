"""Minimal Python SDK example for media-qc-gate."""

from __future__ import annotations

import sys

from media_qc_gate import evaluate_media, format_markdown_report


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python examples/evaluate_clip.py <path/to/clip.mp4> [reference.png]")
        raise SystemExit(1)
    ref = sys.argv[2] if len(sys.argv) > 2 else None
    report = evaluate_media(sys.argv[1], reference_image_path=ref, model_tag="demo-model")
    print(format_markdown_report(report))


if __name__ == "__main__":
    main()
