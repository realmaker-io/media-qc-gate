"""Command-line interface for media-qc-gate (`evaluate`, `compare`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from media_qc_gate import __version__
from media_qc_gate.gate import evaluate_media, format_markdown_report


def _cmd_evaluate(args: argparse.Namespace) -> int:
    report = evaluate_media(
        args.media,
        reference_image_path=args.reference,
        model_tag=args.model or "",
        vocation_domain=args.domain or "",
    )
    if args.format == "markdown":
        out_text = format_markdown_report(report)
    else:
        out_text = report.model_dump_json(indent=2) + "\n"

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(out_text, encoding="utf-8")
    else:
        sys.stdout.write(out_text)

    if report.verdict == "BLOCK":
        return 2
    if report.verdict == "WARN" and args.strict:
        return 1
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    reports = [
        evaluate_media(
            path,
            reference_image_path=args.reference,
            model_tag=Path(path).stem,
            vocation_domain=args.domain or "",
        )
        for path in args.media
    ]
    ranked = sorted(reports, key=lambda r: (r.verdict == "PASS", r.overall_score), reverse=True)
    payload = {
        "schema_version": "media-qc-gate-compare/v0.1",
        "winner": ranked[0].model_tag if ranked else "",
        "winner_score": ranked[0].overall_score if ranked else 0.0,
        "reports": [r.model_dump() for r in ranked],
    }
    out_text = json.dumps(payload, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(out_text, encoding="utf-8")
    else:
        sys.stdout.write(out_text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="media-qc-gate",
        description="Empirical video/audio quality-control gate for multi-model AI generation pipelines.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    ev = sub.add_parser("evaluate", help="Evaluate one video clip across all 4 QC metrics.")
    ev.add_argument("media", help="Path to video clip (.mp4, .mov, .webm).")
    ev.add_argument("--reference", help="Optional anchor reference frame (.png, .jpg) for character drift.")
    ev.add_argument("--model", help="Optional generator model tag (e.g., kling-4.0, seedance-2.5).")
    ev.add_argument("--domain", help="Optional real-world vocation domain label.")
    ev.add_argument("--format", choices=("json", "markdown"), default="json")
    ev.add_argument("--out", help="Write report to a file instead of stdout.")
    ev.add_argument("--strict", action="store_true", help="Exit 1 on WARN as well as 2 on BLOCK.")
    ev.set_defaults(func=_cmd_evaluate)

    cmp_p = sub.add_parser("compare", help="Compare multiple candidate renders side by side.")
    cmp_p.add_argument("media", nargs="+", help="Two or more candidate video paths.")
    cmp_p.add_argument("--reference", help="Optional shared anchor reference frame.")
    cmp_p.add_argument("--domain", help="Optional vocation domain label.")
    cmp_p.add_argument("--out", help="Optional JSON output file.")
    cmp_p.set_defaults(func=_cmd_compare)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
