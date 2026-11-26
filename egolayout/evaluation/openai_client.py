from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import os
import random
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from egolayout.benchmark.manifest import load_manifest
from .progress import SceneProgress
from .schema import load_prompts, parse_and_validate_with_metadata


BROWSER_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) "
    "AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"
)


def run_inference(
    manifest_path: Path | str,
    run_dir: Path | str,
    ground_truth_dir: Path | str,
    model: str,
    base_url: str,
    prompt_path: Path | str,
    api_key_env: str = "OPENAI_API_KEY",
    api_format: str = "openai",
    workers: int = 4,
    timeout_seconds: float = 180.0,
    max_retries: int = 4,
    temperature: float | None = None,
    response_format_json: bool = False,
    retry_failed: bool = False,
    sources: set[str] | None = None,
    limit: int | None = None,
    raise_worker_errors: bool = False,
    reuse_completed: bool = True,
) -> dict[str, Any]:
    manifest = load_manifest(manifest_path)
    system_prompt, user_prompt = load_prompts(prompt_path)
    api_key = os.environ.get(api_key_env, "")
    if api_format not in {"openai", "anthropic"}:
        raise ValueError(f"Unsupported API format: {api_format}")
    endpoint = _api_endpoint(base_url, api_format)
    selected_scenes = [
        scene for scene in manifest["scenes"] if not sources or scene["source"] in sources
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
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "version": 2,
        "manifest": str(Path(manifest_path).resolve()),
        "ground_truth_dir": str(ground_truth_dir.resolve()),
        "model": model,
        "api_format": api_format,
        "endpoint": endpoint,
        "prompt": str(Path(prompt_path).resolve()),
        "prompt_sha256": hashlib.sha256(
            (system_prompt + "\n" + user_prompt).encode("utf-8")
        ).hexdigest(),
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "temperature": temperature,
        "response_format_json": response_format_json,
    }
    _assert_compatible_run_config(run_dir / "run_config.json", config)
    _atomic_json(run_dir / "run_config.json", config)

    pending: list[dict[str, Any]] = []
    reused = 0
    for scene in scenes:
        output = _response_path(run_dir, scene)
        if reuse_completed and output.is_file():
            existing = _load_json_safely(output)
            status = existing.get("request_status") if isinstance(existing, dict) else None
            query_matches = bool(
                isinstance(existing, dict)
                and existing.get("evaluation_query_sha256")
                == scene["_evaluation_query_sha256"]
            )
            if query_matches and (
                status == "complete" or (status == "failed" and not retry_failed)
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
    progress_details = {
        "complete": counts["complete"],
        "failed": counts["failed"],
        "reused": counts["reused"],
    }
    progress = SceneProgress(
        "inference",
        len(selected_scenes),
        initial=reused + skipped_no_query,
        details=progress_details,
    )
    if workers == 1:
        for scene in pending:
            status = _run_scene_and_update_counts(
                scene,
                run_dir,
                model,
                endpoint,
                api_key,
                api_format,
                system_prompt,
                user_prompt,
                timeout_seconds,
                max_retries,
                temperature,
                response_format_json,
                config["prompt_sha256"],
                counts,
                raise_worker_errors,
            )
            progress.update(
                scene_id=scene["scene_id"],
                status=status,
                details=_inference_progress_details(counts),
            )
            if status == "failed":
                _report_scene_failure(progress, run_dir, scene)
    else:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
            future_to_scene = {
                executor.submit(
                    _run_scene,
                    scene,
                    run_dir,
                    model,
                    endpoint,
                    api_key,
                    api_format,
                    system_prompt,
                    user_prompt,
                    timeout_seconds,
                    max_retries,
                    temperature,
                    response_format_json,
                    config["prompt_sha256"],
                ): scene
                for scene in pending
            }
            for future in as_completed(future_to_scene):
                scene = future_to_scene[future]
                try:
                    result = future.result()
                    counts[result["request_status"]] += 1
                except Exception as exc:
                    _save_worker_failure(run_dir, scene, exc)
                    counts["failed"] += 1
                    status = "failed"
                else:
                    status = result["request_status"]
                progress.update(
                    scene_id=scene["scene_id"],
                    status=status,
                    details=_inference_progress_details(counts),
                )
                if status == "failed":
                    _report_scene_failure(progress, run_dir, scene)
    progress.finish(details=_inference_progress_details(counts))
    summary = {"counts": counts, "run_config": config}
    _atomic_json(run_dir / "inference_summary.json", summary)
    return summary


def _run_scene_and_update_counts(
    scene: dict[str, Any],
    run_dir: Path,
    model: str,
    endpoint: str,
    api_key: str,
    api_format: str,
    system_prompt: str,
    user_prompt: str,
    timeout_seconds: float,
    max_retries: int,
    temperature: float | None,
    response_format_json: bool,
    prompt_sha256: str,
    counts: dict[str, int],
    raise_worker_errors: bool,
) -> str:
    try:
        result = _run_scene(
            scene,
            run_dir,
            model,
            endpoint,
            api_key,
            api_format,
            system_prompt,
            user_prompt,
            timeout_seconds,
            max_retries,
            temperature,
            response_format_json,
            prompt_sha256,
        )
        status = result["request_status"]
        counts[status] += 1
    except Exception as exc:
        _save_worker_failure(run_dir, scene, exc)
        counts["failed"] += 1
        if raise_worker_errors:
            raise
        status = "failed"
    return status


def _inference_progress_details(counts: dict[str, int]) -> dict[str, int]:
    return {
        "complete": counts["complete"],
        "failed": counts["failed"],
        "reused": counts["reused"],
        "skipped_no_query": counts["skipped_no_query"],
    }


def _report_scene_failure(
    progress: SceneProgress,
    run_dir: Path,
    scene: dict[str, Any],
) -> None:
    result = _load_json_safely(_response_path(run_dir, scene))
    result = result if isinstance(result, dict) else {}
    parts = [
        "[evaluation:inference:error]",
        f"scene={scene['scene_id']}",
    ]
    status_code = result.get("status_code")
    if status_code is not None:
        parts.append(f"status_code={status_code}")
    attempts = result.get("attempts")
    if isinstance(attempts, list):
        parts.append(f"attempts={len(attempts)}")
    error = " ".join(str(result.get("error") or "unknown request failure").split())
    if len(error) > 1200:
        error = error[:1197] + "..."
    parts.append(f"error={error}")
    progress.log(" ".join(parts))


def _save_worker_failure(run_dir: Path, scene: dict[str, Any], exc: Exception) -> None:
    output = _response_path(run_dir, scene)
    output.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(
        output,
        {
            "version": 2,
            "scene_id": scene["scene_id"],
            "source": scene["source"],
            "request_status": "failed",
            "evaluation_query": scene.get("_evaluation_query", []),
            "evaluation_query_sha256": scene.get("_evaluation_query_sha256"),
            "error": f"worker_failure: {exc}",
        },
    )


def _run_scene(
    scene: dict[str, Any],
    run_dir: Path,
    model: str,
    endpoint: str,
    api_key: str,
    api_format: str,
    system_prompt: str,
    user_prompt: str,
    timeout_seconds: float,
    max_retries: int,
    temperature: float | None,
    response_format_json: bool,
    prompt_sha256: str,
) -> dict[str, Any]:
    started_at = datetime.now(timezone.utc).isoformat()
    query_objects = scene["_evaluation_query"]
    rendered_user_prompt = _render_user_prompt(user_prompt, query_objects)
    scene_prompt_sha256 = hashlib.sha256(
        (system_prompt + "\n" + rendered_user_prompt).encode("utf-8")
    ).hexdigest()
    image_parts = []
    image_records = []
    for image in scene["images"]:
        path = Path(image["path"])
        stat = path.stat()
        expected_size = image.get("size_bytes")
        expected_mtime = image.get("mtime_ns")
        if expected_size is not None and stat.st_size != expected_size:
            raise ValueError(f"Frozen image size changed after manifest creation: {path}")
        if expected_mtime is not None and stat.st_mtime_ns != expected_mtime:
            raise ValueError(f"Frozen image timestamp changed after manifest creation: {path}")
        data = path.read_bytes()
        mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
        encoded = base64.b64encode(data).decode("ascii")
        if api_format == "anthropic":
            image_parts.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": mime,
                        "data": encoded,
                    },
                }
            )
        else:
            image_parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{encoded}"},
                }
            )
        image_records.append(
            {
                "name": image["name"],
                "sha256": hashlib.sha256(data).hexdigest(),
                "size_bytes": len(data),
            }
        )
    if api_format == "anthropic":
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": 4096,
            "thinking": {"type": "disabled"},
            "system": system_prompt,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": rendered_user_prompt},
                        *image_parts,
                    ],
                },
            ],
        }
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": BROWSER_USER_AGENT,
            "anthropic-version": "2023-06-01",
        }
        if api_key:
            headers["x-api-key"] = api_key
            headers["Authorization"] = f"Bearer {api_key}"
    else:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": rendered_user_prompt},
                        *image_parts,
                    ],
                },
            ],
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if response_format_json:
            payload["response_format"] = {"type": "json_object"}
        headers = {
            "Content-Type": "application/json",
            "User-Agent": BROWSER_USER_AGENT,
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    attempts: list[dict[str, Any]] = []
    started = time.monotonic()
    api_response: Any = None
    raw_content = ""
    status_code: int | None = None
    terminal_error: str | None = None
    response_headers: dict[str, str] = {}

    for attempt in range(max_retries + 1):
        attempt_started = time.monotonic()
        try:
            request = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                status_code = int(response.status)
                raw_body = response.read().decode("utf-8", errors="replace")
                response_headers = {
                    key.lower(): value
                    for key, value in response.headers.items()
                    if key.lower() in {"x-request-id", "request-id", "retry-after"}
                }
            api_response = json.loads(raw_body)
            raw_content = _extract_content(api_response)
            attempts.append(
                {"attempt": attempt + 1, "status_code": status_code, "seconds": time.monotonic() - attempt_started}
            )
            terminal_error = None
            break
        except urllib.error.HTTPError as exc:
            status_code = int(exc.code)
            error_body = exc.read().decode("utf-8", errors="replace")
            terminal_error = f"HTTP {status_code}: {error_body[:2000]}"
            attempts.append(
                {"attempt": attempt + 1, "status_code": status_code, "seconds": time.monotonic() - attempt_started, "error": terminal_error}
            )
            if status_code not in {408, 409, 429} and status_code < 500:
                break
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
            terminal_error = f"{type(exc).__name__}: {exc}"
            attempts.append(
                {"attempt": attempt + 1, "status_code": status_code, "seconds": time.monotonic() - attempt_started, "error": terminal_error}
            )
        if attempt < max_retries:
            time.sleep(min(30.0, (2**attempt) + random.random()))

    parsed_output, validation_errors, parsing = parse_and_validate_with_metadata(
        raw_content, len(scene["images"])
    )
    result = {
        "version": 2,
        "scene_id": scene["scene_id"],
        "source": scene["source"],
        "request_status": "complete" if terminal_error is None else "failed",
        "started_at": started_at,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "latency_seconds": time.monotonic() - started,
        "model": model,
        "endpoint": endpoint,
        "prompt_template_sha256": prompt_sha256,
        "prompt_sha256": scene_prompt_sha256,
        "evaluation_query": query_objects,
        "evaluation_query_sha256": scene["_evaluation_query_sha256"],
        "images": image_records,
        "attempts": attempts,
        "status_code": status_code,
        "response_headers": response_headers,
        "usage": api_response.get("usage") if isinstance(api_response, dict) else None,
        "raw_content": raw_content,
        "parsed_output": parsed_output,
        "validation_errors": validation_errors,
        "parsing": parsing,
        "api_response": api_response,
        "error": terminal_error,
    }
    output = _response_path(run_dir, scene)
    output.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(output, result)
    return result


def _extract_content(response: Any) -> str:
    content = response.get("content") if isinstance(response, dict) else None
    if isinstance(content, list):
        text = "".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
        if text:
            return text

    choices = response.get("choices") if isinstance(response, dict) else None
    if not isinstance(choices, list) or not choices:
        raise ValueError("API response has no text content")
    message = choices[0].get("message", {})
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(part.get("text", "")) for part in content if isinstance(part, dict)
        )
    raise ValueError("OpenAI-compatible message content is neither string nor list")


def _scene_with_evaluation_query(
    scene: dict[str, Any], ground_truth_dir: Path
) -> dict[str, Any] | None:
    path = ground_truth_dir / scene["source"] / f"{scene['scene_id']}.json"
    ground_truth = _load_json_safely(path)
    if not isinstance(ground_truth, dict) or ground_truth.get("evaluation_status") != "evaluable":
        return None
    query = ground_truth.get("evaluation_query", {}).get("objects")
    if not isinstance(query, list) or not query:
        return None
    normalized_query = [
        {"id": str(item["id"]), "label": str(item["label"])}
        for item in query
        if isinstance(item, dict) and item.get("id") and item.get("label")
    ]
    if len(normalized_query) != len(query):
        raise ValueError(f"Invalid evaluation query in {path}")
    encoded = json.dumps(normalized_query, sort_keys=True, separators=(",", ":")).encode("utf-8")
    prepared = dict(scene)
    prepared["_evaluation_query"] = normalized_query
    prepared["_evaluation_query_sha256"] = hashlib.sha256(encoded).hexdigest()
    return prepared


def _render_user_prompt(template: str, query_objects: list[dict[str, str]]) -> str:
    placeholder = "{{TARGET_OBJECTS}}"
    if placeholder not in template:
        raise ValueError(f"User prompt is missing required placeholder {placeholder}")
    lines = [f"- {item['id']}: {item['label']}" for item in query_objects]
    return template.replace(placeholder, "\n".join(lines))


def _api_endpoint(base_url: str, api_format: str) -> str:
    value = base_url.rstrip("/")
    if api_format == "anthropic":
        return value if value.endswith("/messages") else value + "/messages"
    return value if value.endswith("/chat/completions") else value + "/chat/completions"


def _response_path(run_dir: Path, scene: dict[str, Any]) -> Path:
    return run_dir / "responses" / scene["source"] / f"{scene['scene_id']}.json"


def _load_json_safely(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _assert_compatible_run_config(path: Path, current: dict[str, Any]) -> None:
    existing = _load_json_safely(path)
    if not isinstance(existing, dict):
        return
    if "api_format" not in existing:
        endpoint = str(existing.get("endpoint", ""))
        existing["api_format"] = "anthropic" if endpoint.endswith("/messages") else "openai"
    identity_fields = (
        "manifest",
        "ground_truth_dir",
        "model",
        "api_format",
        "endpoint",
        "prompt_sha256",
        "temperature",
        "response_format_json",
    )
    # print(existing)
    # print("=======")
    # print(current)
    changed = [field for field in identity_fields if existing.get(field) != current.get(field)]
    if changed:
        raise ValueError(
            f"Run directory already belongs to a different evaluation ({', '.join(changed)} changed): {path.parent}"
        )


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)
