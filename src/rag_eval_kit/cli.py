"""Command-line interface for rag-eval-kit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .core import EvaluationError, evaluate, load_cases, load_outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-eval-kit",
        description="Run transparent, offline checks for RAG system outputs.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    evaluate_parser = subparsers.add_parser(
        "evaluate", help="score a JSONL cases file against a JSONL outputs file"
    )
    evaluate_parser.add_argument("--cases", required=True, help="path to cases.jsonl")
    evaluate_parser.add_argument("--outputs", required=True, help="path to outputs.jsonl")
    evaluate_parser.add_argument(
        "--report", default="rag-eval-report.json", help="output JSON report path"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "evaluate":
        try:
            report = evaluate(load_cases(args.cases), load_outputs(args.outputs))
            report_text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
            Path(args.report).write_text(report_text, encoding="utf-8")
        except (EvaluationError, OSError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"Wrote {report['summary']['case_count']} case results to {args.report}")
        print(json.dumps(report["summary"], ensure_ascii=False, sort_keys=True))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
