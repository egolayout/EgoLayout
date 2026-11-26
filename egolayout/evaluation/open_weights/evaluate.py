from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from egolayout.benchmark.manifest import load_manifest
from egolayout.evaluation.openai_client import (
    _load_json_safely,
    _render_user_prompt,
    _response_path,
    _scene_with_evaluation_query,
)
from egolayout.evaluation.progress import SceneProgress
from egolayout.evaluation.schema import load_prompts, parse_and_validate_with_metadata

from .common import atomic_json, load_json, set_deterministic


DEFAULT_REGISTRY = Path(__file__).with_name("model_registry.json")
DEFAULT_PROMPT = Path(__file__).resolve().parents[1] / "prompt.md"


def run_local_evaluation(
    *,
    manifest_path: Path | str,
    run_dir: Path | str,
    ground_truth_dir: Path | str,
    model_key: str,
    prompt_path: Path | str = DEFAULT_PROMPT,
    registry_path: Path | str = DEFAULT_REGISTRY,
    device: str = "cuda:0",
    model_path: Path | None = None,
    repo_path: Path | None = None,
    geometry_path: Path | None = None,
    seed: int = 20260723,
    max_new_tokens: int = 1024,
    num_beams: int = 1,
    retry_failed: bool = False,
    sources: set[str] | None = None,
    limit: int | None = None,
    reuse_completed: bool = True,
    adapter_override: Any | None = None,
) -> dict[str, Any]:
    """Run one local model over the same frozen EgoLayout-Bench corpus and schema."""
    registry = load_json(registry_path)
    if model_key not in registry:
        raise ValueError(
            f"Unknown model {model_key!r}; choose from {sorted(registry)}"
        )
    entry = registry[model_key]
    model_path = Path(model_path or entry.get("model_path", Path("checkpoints") / model_key)).resolve()
    repo_path = repo_path or entry.get("official_repo")
    if repo_path is None and entry.get("repository"):
        repo_path = Path("third_party") / entry["repository"].rsplit("/", 1)[-1].removesuffix(".git")
    if repo_path is not None:
        repo_path = Path(repo_path).resolve()
    if adapter_override is None and not model_path.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {model_path}")
    if adapter_override is None and repo_path is not None and not repo_path.is_dir():
        raise FileNotFoundError(f"Official repository does not exist: {repo_path}")
    adapter_kwargs = dict(entry.get("adapter_kwargs", {}))
    if entry.get("geometry_model_id"):
        geometry_path = Path(geometry_path or "checkpoints/VGGT-1B").resolve()
        if adapter_override is None and not geometry_path.exists():
            raise FileNotFoundError(f"Geometry checkpoint does not exist: {geometry_path}")
        adapter_kwargs["geometry_model_path"] = str(geometry_path)

    manifest = load_manifest(manifest_path)
    system_prompt, user_prompt = load_prompts(prompt_path)
    selected_scenes = [
        scene
        for scene in manifest["scenes"]
        if not sources or scene["source"] in sources
    ]
    if limit is not None:
        selected_scenes = selected_scenes[:limit]

    ground_truth_dir = Path(ground_truth_dir)
    scenes: list[dict[str, Any]] = []
    skipped_no_query = 0
    for scene in selected_scenes:
        prepared = _scene_with_evaluation_query(scene, ground_truth_dir)
        if prepared is None:
            skipped_no_query += 1
            continue
        scenes.append(prepared)

    generation = {
        "max_new_tokens": max_new_tokens,
        "num_beams": num_beams,
    }
    prompt_sha256 = hashlib.sha256(
        (system_prompt + "\n" + user_prompt).encode("utf-8")
    ).hexdigest()
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "version": 2,
        "execution_backend": "local_open_weight_adapter",
        "manifest": str(Path(manifest_path).resolve()),
        "ground_truth_dir": str(ground_truth_dir.resolve()),
        "model": model_key,
        "model_id": entry.get("model_id"),
        "model_revision": entry.get("revision"),
        "endpoint": f"local://{model_key}",
        "prompt": str(Path(prompt_path).resolve()),
        "prompt_sha256": prompt_sha256,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "generation": generation,
        "seed": seed,
        "adapter": entry["adapter"],
        "adapter_kwargs": adapter_kwargs,
        "model_path": str(model_path),
        "repository": str(repo_path) if repo_path else None,
    }
    _assert_compatible_local_run_config(run_dir / "run_config.json", config)
    atomic_json(run_dir / "run_config.json", config)

    pending: list[dict[str, Any]] = []
    reused = 0
    for scene in scenes:
        output = _response_path(run_dir, scene)
        existing = _load_json_safely(output) if output.is_file() else None
        status = (
            existing.get("request_status")
            if isinstance(existing, dict)
            else None
        )
        query_matches = bool(
            isinstance(existing, dict)
            and existing.get("evaluation_query_sha256")
            == scene["_evaluation_query_sha256"]
        )
        if reuse_completed and query_matches and (
            status == "complete"
            or (status == "failed" and not retry_failed)
        ):
            reused += 1
            continue
        pending.append(scene)

    counts = {
        "selected": len(selected_scenes),
        "queryable": len(scenes),
        "skipped_no_query": skipped_no_query,
        "pending": len(pending),
        "reused": reused,
        "complete": 0,
        "failed": 0,
    }
    progress = SceneProgress(
        f"local-inference:{model_key}",
        len(selected_scenes),
        initial=reused + skipped_no_query,
        details=_progress_details(counts),
    )

    adapter = (
        adapter_override
        if adapter_override is not None
        else importlib.import_module(entry["adapter"])
    )
    set_deterministic(seed)

    for scene in pending:
        try:
            result = _run_local_scene(
                scene=scene,
                run_dir=run_dir,
                model_key=model_key,
                entry=entry,
                adapter=adapter,
                adapter_kwargs=adapter_kwargs,
                model_path=model_path,
                repo_path=repo_path,
                device=device,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                generation=generation,
                prompt_sha256=prompt_sha256,
            )
            status = result["request_status"]
        except Exception as exc:
            status = "failed"
            _save_local_failure(
                run_dir=run_dir,
                scene=scene,
                model_key=model_key,
                prompt_sha256=prompt_sha256,
                error=exc,
            )
            _release_failed_inference_cache()
            progress.log(
                f"[open_weight_bench:error] model={model_key} "
                f"scene={scene['scene_id']} error={type(exc).__name__}: {exc}"
            )
        counts[status] += 1
        progress.update(
            scene_id=scene["scene_id"],
            status=status,
            details=_progress_details(counts),
        )

    progress.finish(details=_progress_details(counts))
    summary = {"counts": counts, "run_config": config}
    atomic_json(run_dir / "inference_summary.json", summary)
    return summary


def _run_local_scene(
    *,
    scene: dict[str, Any],
    run_dir: Path,
    model_key: str,
    entry: dict[str, Any],
    adapter: Any,
    adapter_kwargs: dict[str, Any],
    model_path: Path,
    repo_path: Path | None,
    device: str,
    system_prompt: str,
    user_prompt: str,
    generation: dict[str, int],
    prompt_sha256: str,
) -> dict[str, Any]:
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.monotonic()
    rendered_user_prompt = _render_user_prompt(
        user_prompt, scene["_evaluation_query"]
    )
    scene_prompt_sha256 = hashlib.sha256(
        (system_prompt + "\n" + rendered_user_prompt).encode("utf-8")
    ).hexdigest()

    image_paths: list[Path] = []
    image_records: list[dict[str, Any]] = []
    for image in scene["images"]:
        path = Path(image["path"])
        stat = path.stat()
        if (
            image.get("size_bytes") is not None
            and stat.st_size != image["size_bytes"]
        ):
            raise ValueError(
                f"Frozen image size changed after manifest creation: {path}"
            )
        if (
            image.get("mtime_ns") is not None
            and stat.st_mtime_ns != image["mtime_ns"]
        ):
            raise ValueError(
                f"Frozen image timestamp changed after manifest creation: {path}"
            )
        data = path.read_bytes()
        image_paths.append(path)
        image_records.append(
            {
                "name": image["name"],
                "sha256": hashlib.sha256(data).hexdigest(),
                "size_bytes": len(data),
            }
        )

    attempt_started = time.monotonic()
    raw_result = adapter.run(
        model_path=model_path,
        repo_path=repo_path,
        image_paths=image_paths,
        system_prompt=system_prompt,
        prompt=rendered_user_prompt,
        generation=generation,
        device=device,
        **adapter_kwargs,
    )
    if not isinstance(raw_result, dict):
        raise TypeError("Adapter result must be a dictionary")
    raw_content = raw_result.get("raw_text", "")
    if not isinstance(raw_content, str):
        raw_content = str(raw_content)
    parsed_output, validation_errors, parsing = (
        parse_and_validate_with_metadata(raw_content, len(image_paths))
    )
    result = {
        "version": 2,
        "scene_id": scene["scene_id"],
        "source": scene["source"],
        "request_status": "complete",
        "started_at": started_at,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "latency_seconds": time.monotonic() - started,
        "model": model_key,
        "model_id": entry.get("model_id"),
        "model_revision": entry.get("revision"),
        "endpoint": f"local://{model_key}",
        "prompt_template_sha256": prompt_sha256,
        "prompt_sha256": scene_prompt_sha256,
        "evaluation_query": scene["_evaluation_query"],
        "evaluation_query_sha256": scene["_evaluation_query_sha256"],
        "images": image_records,
        "attempts": [
            {
                "attempt": 1,
                "status_code": None,
                "seconds": time.monotonic() - attempt_started,
            }
        ],
        "status_code": None,
        "response_headers": {},
        "usage": None,
        "raw_content": raw_content,
        "parsed_output": parsed_output,
        "validation_errors": validation_errors,
        "parsing": parsing,
        "api_response": None,
        "input_adaptation": raw_result.get("input_adaptation"),
        "error": None,
    }
    output = _response_path(run_dir, scene)
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, result)
    return result


def _save_local_failure(
    *,
    run_dir: Path,
    scene: dict[str, Any],
    model_key: str,
    prompt_sha256: str,
    error: Exception,
) -> None:
    output = _response_path(run_dir, scene)
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(
        output,
        {
            "version": 2,
            "scene_id": scene["scene_id"],
            "source": scene["source"],
            "request_status": "failed",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "model": model_key,
            "endpoint": f"local://{model_key}",
            "prompt_template_sha256": prompt_sha256,
            "evaluation_query": scene.get("_evaluation_query", []),
            "evaluation_query_sha256": scene.get(
                "_evaluation_query_sha256"
            ),
            "attempts": [],
            "raw_content": "",
            "parsed_output": None,
            "validation_errors": ["inference_failed"],
            "parsing": None,
            "api_response": None,
            "error": f"{type(error).__name__}: {error}",
        },
    )


def _release_failed_inference_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except (ImportError, RuntimeError):
        pass


def _progress_details(counts: dict[str, int]) -> dict[str, int]:
    return {
        "complete": counts["complete"],
        "failed": counts["failed"],
        "reused": counts["reused"],
        "skipped_no_query": counts["skipped_no_query"],
    }


def _assert_compatible_local_run_config(
    path: Path, current: dict[str, Any]
) -> None:
    existing = _load_json_safely(path)
    if not isinstance(existing, dict):
        return
    identity_fields = (
        "execution_backend",
        "manifest",
        "ground_truth_dir",
        "model",
        "model_id",
        "model_revision",
        "endpoint",
        "prompt_sha256",
        "generation",
        "seed",
        "adapter",
        "adapter_kwargs",
    )
    changed = [
        field
        for field in identity_fields
        if existing.get(field) != current.get(field)
    ]
    if changed:
        raise ValueError(
            "Run directory already belongs to a different evaluation "
            f"({', '.join(changed)} changed): {path.parent}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate one local open-weight model with the EgoLayout-Bench corpus, "
            "prompt, response schema, resume policy, and metrics."
        )
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--ground-truth-dir", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model-path", type=Path, help="Local checkpoint snapshot")
    parser.add_argument("--repo-path", type=Path, help="Local official model repository")
    parser.add_argument("--geometry-path", type=Path, help="SpatialStack VGGT checkpoint")
    parser.add_argument("--seed", type=int, default=20260723)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument(
        "--source", action="append", choices=("scannetpp", "ego4d")
    )
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_local_evaluation(
        manifest_path=args.manifest,
        run_dir=args.run_dir,
        ground_truth_dir=args.ground_truth_dir,
        model_key=args.model,
        prompt_path=args.prompt,
        registry_path=args.registry,
        device=args.device,
        model_path=args.model_path,
        repo_path=args.repo_path,
        geometry_path=args.geometry_path,
        seed=args.seed,
        max_new_tokens=args.max_new_tokens,
        num_beams=args.num_beams,
        retry_failed=args.retry_failed,
        sources=set(args.source) if args.source else None,
        limit=args.limit,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
