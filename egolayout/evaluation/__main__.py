from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from egolayout.benchmark.manifest import DEFAULT_EGO4D_ROOT, DEFAULT_SCANNET_ROOT, build_manifest
from egolayout.benchmark.queries import prepare_ground_truth
from .metrics import score_run
from .openai_client import run_inference


API_MODELS = {
    "claude-sonnet-5": "anthropic",
    "gemini-3.1-pro-preview": "openai",
    "gpt-5.6-sol": "openai",
    "qwen3.7-plus": "openai",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate multimodal models on EgoLayout-Bench")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build-manifest", help="Freeze the reviewed ScanNet++ and Ego4D samples")
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--scannet-root", type=Path, default=DEFAULT_SCANNET_ROOT)
    build.add_argument("--ego4d-root", type=Path, default=DEFAULT_EGO4D_ROOT)
    build.add_argument(
        "--scannet-count",
        type=int,
        default=0,
        help="deterministically sample this many eligible scenes; 0 selects all",
    )
    build.add_argument("--ego4d-count", type=int, default=None, help="number of eligible Ego4D scenes; omit to use all")
    build.add_argument("--seed", type=int, default=20260723)
    build.add_argument("--ego4d-audit", type=Path, help="Manually accepted Ego4D scenes")
    build.add_argument("--scannet-audit", type=Path, help="Optional ScanNet++ audited scene manifest")

    prepare = subparsers.add_parser("prepare", help="Compile evaluation targets from 3D annotations")
    prepare.add_argument("--manifest", type=Path, required=True)
    prepare.add_argument("--output-dir", type=Path, required=True)
    prepare.add_argument("--overwrite", action="store_true")

    run = subparsers.add_parser("run", help="Call an OpenAI or Anthropic multimodal endpoint")
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--run-dir", type=Path, required=True)
    run.add_argument("--ground-truth-dir", type=Path, required=True)
    run.add_argument("--prompt", type=Path, default=Path(__file__).with_name("prompt.md"))
    run.add_argument("--model", default=os.environ.get("OPENAI_MODEL"))
    run.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL"))
    run.add_argument("--api-key-env", default="OPENAI_API_KEY")
    run.add_argument("--api-format", choices=("openai", "anthropic"))
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--timeout-seconds", type=float, default=180.0)
    run.add_argument("--max-retries", type=int, default=4)
    run.add_argument("--temperature", type=float, help="Omit to use the endpoint default")
    run.add_argument("--response-format-json", action="store_true")
    run.add_argument("--retry-failed", action="store_true")
    run.add_argument("--source", action="append", choices=("scannetpp", "ego4d"))
    run.add_argument("--limit", type=int)

    score = subparsers.add_parser("score", help="Score saved model responses")
    score.add_argument("--manifest", type=Path, required=True)
    score.add_argument("--run-dir", type=Path, required=True)
    score.add_argument("--ground-truth-dir", type=Path, required=True)
    score.add_argument("--source", action="append", choices=("scannetpp", "ego4d"))
    score.add_argument("--limit", type=int)

    args = parser.parse_args()
    if args.command == "build-manifest":
        result = build_manifest(
            output_path=args.output,
            scannet_root=args.scannet_root,
            ego4d_root=args.ego4d_root,
            ego4d_count=args.ego4d_count,
            seed=args.seed,
            scannet_count=args.scannet_count,
            scannet_audit=args.scannet_audit,
            ego4d_audit=args.ego4d_audit,
        )
        _print({"manifest": str(args.output), "counts": result["counts"]})
    elif args.command == "prepare":
        result = prepare_ground_truth(args.manifest, args.output_dir, args.overwrite)
        _print(result)
        if result["counts"]["failed"]:
            raise SystemExit(1)
    elif args.command == "run":
        if not args.model or not args.base_url:
            parser.error("run requires --model/OPENAI_MODEL and --base-url/OPENAI_BASE_URL")
        _print(
            run_inference(
                manifest_path=args.manifest,
                run_dir=args.run_dir,
                ground_truth_dir=args.ground_truth_dir,
                model=args.model,
                base_url=args.base_url,
                prompt_path=args.prompt,
                api_key_env=args.api_key_env,
                api_format=args.api_format or API_MODELS.get(args.model, "openai"),
                workers=args.workers,
                timeout_seconds=args.timeout_seconds,
                max_retries=args.max_retries,
                temperature=args.temperature,
                response_format_json=args.response_format_json,
                retry_failed=args.retry_failed,
                sources=set(args.source) if args.source else None,
                limit=args.limit,
            )
        )
    elif args.command == "score":
        result = score_run(
            args.manifest,
            args.run_dir,
            args.ground_truth_dir,
            sources=set(args.source) if args.source else None,
            limit=args.limit,
        )
        _print({"metrics": str(args.run_dir / "metrics.json"), "paper_scores": result["paper_scores"]})


def _print(value: object) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
