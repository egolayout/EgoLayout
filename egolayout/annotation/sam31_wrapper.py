"""Wrapper for running SAM3.1 video text-prompt tracking.

The wrapper adapts the official ``facebookresearch/sam3`` SAM3.1 multiplex
video predictor API into this project's stable Stage 3 contract:
``tracks.json`` plus binary mask PNG files under ``masks/``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import sys
import time
import uuid
from dataclasses import dataclass
from inspect import signature
from pathlib import Path
from types import MethodType
from typing import Any

from .sam31_tracking import run_resilient_sam31_tracking

LOGGER = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = Path("checkpoints/SAM3.1")
DEFAULT_CHECKPOINT_NAME = "sam3.1_multiplex.pt"
DEFAULT_OUTPUT_PROB_THRESHOLD = 0.5
DEFAULT_MAX_NUM_OBJECTS = 128
DEFAULT_MULTIPLEX_COUNT = 16
DEFAULT_USE_ROPE_REAL = False
DEFAULT_DETECTION_FRAME_STRIDE = 1
DEFAULT_NATIVE_FRAME_STRIDE = 1
LABEL_CACHE_VERSION = 1
DEFAULT_TRACKING_MAX_DISTANCE = 0.5
DEFAULT_TRACKING_SIZE_FACTOR = 1.5
DEFAULT_TRACKING_MAX_FRAME_GAP = 0
DEFAULT_TRACKING_OUTLIER_MAD_SCALE = 10.0
DEFAULT_TRACKING_MODE = "sam3"
PRECLUSTER_DETECTIONS_FILENAME = "sam31_precluster_detections.json"


@dataclass(frozen=True)
class SAM31Dependencies:
    """Runtime dependencies imported from the official SAM3 code stack."""

    cv2: Any
    np: Any
    torch: Any
    build_sam3_multiplex_video_predictor: Any


def run_sam31(
    frame_dir: Path | str,
    text_prompt: str,
    output_dir: Path | str,
    model_path: Path | str = DEFAULT_MODEL_PATH,
    native_frame_stride: int = 2,
    prompt_boxes_path: Path | str | None = None,
) -> dict[str, Any]:
    """Track each category in its own SAM 3.1 multiplex session."""
    if native_frame_stride < 1:
        raise ValueError("The native frame stride must be positive.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _configure_file_logging(output_dir / "sam31.log")
    frames = _collect_frame_paths(Path(frame_dir))
    indices = _sample_native_frame_indices(
        num_frames=len(frames), frame_stride=native_frame_stride
    )
    paths = [frames[index] for index in indices]
    frame_cache = output_dir / "_sam31_frames"
    _prepare_sam31_frame_dir(frame_paths=paths, sam31_frame_dir=frame_cache)
    model_path = Path(model_path)
    payload = _run_native_tracking_with_label_cache(
        labels=_split_text_prompt(text_prompt),
        output_dir=output_dir,
        sam31_frame_dir=frame_cache,
        source_frame_indices=indices,
        source_frame_paths=paths,
        checkpoint_path=_resolve_checkpoint_path(model_path),
        model_path=model_path,
        native_frame_stride=native_frame_stride,
        prompt_boxes=load_sam31_prompt_boxes(prompt_boxes_path),
    )
    _write_json(output_dir / "tracks.json", payload)
    LOGGER.info("Wrote %d native tracks to %s", len(payload["tracks"]), output_dir)
    return payload


def _sample_native_frame_indices(num_frames: int, frame_stride: int) -> list[int]:
    if num_frames < 1:
        raise ValueError("SAM3.1 requires at least one input frame.")
    if frame_stride < 1:
        raise ValueError("native_frame_stride must be greater than or equal to 1.")
    indices = list(range(0, num_frames, frame_stride))
    if indices[-1] != num_frames - 1:
        indices.append(num_frames - 1)
    return indices


def _run_native_tracking_with_label_cache(
    *,
    labels: list[str],
    output_dir: Path,
    sam31_frame_dir: Path,
    source_frame_indices: list[int],
    source_frame_paths: list[Path],
    checkpoint_path: Path,
    model_path: Path,
    native_frame_stride: int,
    prompt_boxes: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    runtime = {
        "output_prob_threshold": _read_float_env(
            "SAM31_OUTPUT_PROB_THRESHOLD", DEFAULT_OUTPUT_PROB_THRESHOLD
        ),
        "recovery_iou_threshold": _read_float_env("SAM31_RECOVERY_IOU_THRESHOLD", 0.2),
        "recovery_max_frame_gap": _read_int_env("SAM31_RECOVERY_MAX_FRAME_GAP", 8),
        "max_recovery_attempts": _read_int_env("SAM31_MAX_RECOVERY_ATTEMPTS", 8),
        "max_same_anchor_attempts": _read_int_env("SAM31_MAX_SAME_ANCHOR_ATTEMPTS", 1),
        "window_size": _read_int_env("SAM31_TRACKING_WINDOW_SIZE", 0),
    }
    cache_root = output_dir / "label_cache"
    model_config = _sam31_cache_model_config(model_path)
    cache_root.mkdir(parents=True, exist_ok=True)
    entries: dict[str, tuple[Path, dict[str, Any], dict[str, Any], bool]] = {}
    missing: list[tuple[str, Path, dict[str, Any]]] = []
    for label in labels:
        cache_dir = _label_cache_dir(cache_root=cache_root, label=label)
        config = _label_cache_config(
            label=label,
            source_frame_indices=source_frame_indices,
            source_frame_paths=source_frame_paths,
            checkpoint_path=checkpoint_path,
            runtime=runtime,
            model_config=model_config,
            prompt_box=prompt_boxes.get(label),
        )
        cached = _load_label_cache(cache_dir=cache_dir, config=config, label=label)
        if cached is None:
            missing.append((label, cache_dir, config))
        else:
            payload, debug = cached
            entries[label] = (cache_dir, payload, debug, True)
            LOGGER.info("Reusing completed SAM3.1 label cache for %s", label)

    deps: SAM31Dependencies | None = None
    predictor: Any | None = None
    try:
        if missing:
            deps = _load_sam31_dependencies()
            predictor = _build_sam31_predictor(
                deps=deps,
                checkpoint_path=checkpoint_path,
                model_path=model_path,
            )
        for label, cache_dir, config in missing:
            if cache_dir.exists():
                shutil.rmtree(cache_dir)
            cache_dir.mkdir(parents=True, exist_ok=True)
            LOGGER.info("Computing SAM3.1 label cache for %s", label)
            payload = run_resilient_sam31_tracking(
                predictor=predictor,
                sam31_frame_dir=sam31_frame_dir,
                source_frame_indices=source_frame_indices,
                labels=[label],
                output_dir=cache_dir,
                extract_outputs=lambda outputs: _extract_sam31_outputs(outputs, deps),
                save_mask=lambda mask, path: _save_mask_png(mask, path, deps),
                np=deps.np,
                **runtime,
                initial_box_prompts={label: prompt_boxes[label]} if label in prompt_boxes else None,
            )
            debug = _read_json(cache_dir / "sam31_tracking_debug.json")
            completed = (
                isinstance(debug, dict)
                and debug.get("completed_labels") == [label]
                and not debug.get("incomplete_labels")
            )
            _write_json(cache_dir / "tracks.json", payload)
            _write_json(
                cache_dir / "cache_manifest.json",
                {
                    "cache_version": LABEL_CACHE_VERSION,
                    "config": config,
                    "completed": completed,
                },
            )
            entries[label] = (cache_dir, payload, debug if isinstance(debug, dict) else {}, False)
    finally:
        if predictor is not None and hasattr(predictor, "shutdown"):
            predictor.shutdown()

    return _assemble_label_caches(
        labels=labels,
        entries=entries,
        output_dir=output_dir,
        source_frame_indices=source_frame_indices,
        native_frame_stride=native_frame_stride,
        runtime=runtime,
        prompt_boxes=prompt_boxes,
    )


def _sam31_cache_model_config(model_path: Path) -> dict[str, Any]:
    bpe_path = _resolve_bpe_path(model_path)
    bpe_signature = None
    if bpe_path is not None:
        stat = bpe_path.stat()
        bpe_signature = {
            "path": str(bpe_path.resolve()),
            "size": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
        }
    return {
        "max_num_objects": _read_int_env(
            "SAM31_MAX_NUM_OBJECTS", DEFAULT_MAX_NUM_OBJECTS
        ),
        "multiplex_count": _read_int_env(
            "SAM31_MULTIPLEX_COUNT", DEFAULT_MULTIPLEX_COUNT
        ),
        "use_fa3": _read_bool_env("SAM31_USE_FA3", default=False),
        "use_rope_real": _read_bool_env(
            "SAM31_USE_ROPE_REAL", default=DEFAULT_USE_ROPE_REAL
        ),
        "compile": _read_bool_env("SAM31_COMPILE", default=False),
        "warm_up": _read_bool_env("SAM31_WARM_UP", default=False),
        "async_loading_frames": _read_bool_env(
            "SAM31_ASYNC_LOADING_FRAMES", default=False
        ),
        "grounding_batch_size": _read_int_env("SAM31_GROUNDING_BATCH_SIZE", 1),
        "postprocess_batch_size": _read_int_env("SAM31_POSTPROCESS_BATCH_SIZE", 1),
        "bpe": bpe_signature,
    }


def _label_cache_config(
    *,
    label: str,
    source_frame_indices: list[int],
    source_frame_paths: list[Path],
    checkpoint_path: Path,
    runtime: dict[str, Any],
    model_config: dict[str, Any],
    prompt_box: dict[str, Any] | None = None,
) -> dict[str, Any]:
    checkpoint_stat = checkpoint_path.stat()
    prompt_box_config = prompt_box if prompt_box is not None else None
    return {
        "cache_version": LABEL_CACHE_VERSION,
        "label": label,
        "source_frame_indices": source_frame_indices,
        "source_frames": [
            {
                "name": path.name,
                "size": path.stat().st_size,
                "mtime_ns": path.stat().st_mtime_ns,
            }
            for path in source_frame_paths
        ],
        "checkpoint": {
            "path": str(checkpoint_path.resolve()),
            "size": checkpoint_stat.st_size,
            "mtime_ns": checkpoint_stat.st_mtime_ns,
        },
        "runtime": runtime,
        "model_config": model_config,
        "prompt_box": prompt_box_config,
    }


def _label_cache_dir(cache_root: Path, label: str) -> Path:
    digest = hashlib.sha256(label.encode("utf-8")).hexdigest()[:16]
    return cache_root / f"label_{digest}"


def _load_label_cache(
    *,
    cache_dir: Path,
    config: dict[str, Any],
    label: str,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    manifest = _read_json(cache_dir / "cache_manifest.json")
    payload = _read_json(cache_dir / "tracks.json")
    debug = _read_json(cache_dir / "sam31_tracking_debug.json")
    if (
        not isinstance(manifest, dict)
        or manifest.get("cache_version") != LABEL_CACHE_VERSION
        or manifest.get("config") != config
        or manifest.get("completed") is not True
        or not isinstance(payload, dict)
        or not isinstance(payload.get("tracks"), list)
        or not isinstance(debug, dict)
        or debug.get("completed_labels") != [label]
        or debug.get("incomplete_labels")
    ):
        return None
    for track in payload["tracks"]:
        for frame in track.get("frames", []):
            mask_path = frame.get("mask_path")
            if not isinstance(mask_path, str) or not (cache_dir / mask_path).is_file():
                return None
    return payload, debug


def _assemble_label_caches(
    *,
    labels: list[str],
    entries: dict[str, tuple[Path, dict[str, Any], dict[str, Any], bool]],
    output_dir: Path,
    source_frame_indices: list[int],
    native_frame_stride: int,
    runtime: dict[str, Any],
    prompt_boxes: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    masks_dir = output_dir / "masks"
    if masks_dir.exists():
        shutil.rmtree(masks_dir)
    masks_dir.mkdir(parents=True, exist_ok=True)
    tracks: list[dict[str, Any]] = []
    completed_labels: list[str] = []
    recovery_events: list[dict[str, Any]] = []
    cache_status: dict[str, str] = {}
    next_track_id = 1
    for label in labels:
        cache_dir, payload, debug, reused = entries[label]
        cache_status[label] = "reused" if reused else "computed"
        if label in debug.get("completed_labels", []):
            completed_labels.append(label)
        recovery_events.extend(debug.get("recovery_events", []))
        for local_track in payload.get("tracks", []):
            track_id = next_track_id
            next_track_id += 1
            frames: list[dict[str, Any]] = []
            for frame in local_track.get("frames", []):
                frame_index = int(frame["frame_index"])
                target = masks_dir / f"frame_{frame_index:06d}_track_{track_id}.png"
                _link_or_copy(cache_dir / frame["mask_path"], target)
                frames.append(
                    {
                        "frame_index": frame_index,
                        "mask_path": str(target.relative_to(output_dir)),
                        "score": frame.get("score"),
                    }
                )
            tracks.append(
                {
                    "track_id": track_id,
                    "label": str(local_track.get("label", label)),
                    "frames": frames,
                }
            )

    debug_payload = {
        "tracking_mode": "sam3_internal_multiplex",
        "cache_version": LABEL_CACHE_VERSION,
        "native_frame_indices": source_frame_indices,
        "native_frame_stride": native_frame_stride,
        "completed_labels": completed_labels,
        "incomplete_labels": [label for label in labels if label not in completed_labels],
        **runtime,
        "recovery_events": recovery_events,
        "label_cache_status": cache_status,
        "prompt_boxes_signature": sam31_prompt_boxes_signature(prompt_boxes),
        "box_prompt_labels": sorted(prompt_boxes),
    }
    _write_json(output_dir / "sam31_tracking_debug.json", debug_payload)
    return {"tracks": tracks}


def _link_or_copy(source: Path, target: Path) -> None:
    try:
        target.hardlink_to(source)
    except OSError:
        shutil.copy2(source, target)


def _read_json(path: Path) -> Any | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _extract_sam31_outputs(
    outputs: dict[str, Any],
    deps: SAM31Dependencies,
) -> tuple[list[int], Any, list[float | None]]:
    """Normalize SAM3.1 output dictionaries to ids, masks, and scores."""

    raw_masks = _first_present(
        outputs,
        keys=("out_binary_masks", "out_masks", "masks", "out_mask_logits", "mask_logits"),
    )
    if raw_masks is None:
        return [], deps.np.zeros((0, 0, 0), dtype=bool), []

    masks = _to_numpy(raw_masks, deps=deps)
    if masks.ndim == 2:
        masks = masks[None, :, :]
    elif masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    elif masks.ndim > 3:
        masks = deps.np.squeeze(masks)
        if masks.ndim == 2:
            masks = masks[None, :, :]

    if masks.ndim != 3:
        raise ValueError(f"Unsupported SAM3.1 mask shape: {masks.shape}")

    if "out_binary_masks" in outputs or masks.dtype == deps.np.bool_:
        binary_masks = masks.astype(bool)
    else:
        binary_masks = masks > DEFAULT_OUTPUT_PROB_THRESHOLD

    raw_object_ids = _first_present(outputs, keys=("out_obj_ids", "obj_ids", "object_ids"))
    if raw_object_ids is None:
        object_ids = list(range(1, int(binary_masks.shape[0]) + 1))
    else:
        object_ids = [int(value) for value in _to_numpy(raw_object_ids, deps=deps).reshape(-1)]

    if len(object_ids) != int(binary_masks.shape[0]):
        raise ValueError(
            "SAM3.1 returned a different number of object ids and masks: "
            f"{len(object_ids)} ids vs {int(binary_masks.shape[0])} masks"
        )

    raw_scores = _first_present(
        outputs,
        keys=(
            "out_probs",
            "out_scores",
            "scores",
            "object_scores",
            "object_score_logits",
        ),
    )
    scores = _to_optional_float_list(raw_scores, deps=deps)
    scores = [
        score
        if score is not None and deps.np.isfinite(score) and 0.0 <= score <= 1.0
        else None
        for score in scores
    ]
    return object_ids, binary_masks, scores


def _load_sam31_dependencies() -> SAM31Dependencies:
    """Import dependencies for the official SAM3.1 runtime."""

    repo_path = os.environ.get("SAM3_REPO")
    if repo_path and repo_path not in sys.path:
        sys.path.insert(0, repo_path)

    try:
        import cv2
        import numpy as np
        import torch
        from sam3.model_builder import build_sam3_multiplex_video_predictor
    except ImportError as exc:
        raise ImportError(
            "SAM3.1 dependencies are unavailable. Install the official "
            "facebookresearch/sam3 package in the active environment or set "
            "SAM3_REPO to a local checkout. The local checkpoints/SAM3.1 "
            "directory contains weights only, not the SAM3 Python code."
        ) from exc

    return SAM31Dependencies(
        cv2=cv2,
        np=np,
        torch=torch,
        build_sam3_multiplex_video_predictor=build_sam3_multiplex_video_predictor,
    )


def _build_sam31_predictor(
    deps: SAM31Dependencies,
    checkpoint_path: Path,
    model_path: Path,
) -> Any:
    """Build the official SAM3.1 multiplex video predictor."""

    bpe_path = _resolve_bpe_path(model_path)
    kwargs: dict[str, Any] = {
        "checkpoint_path": str(checkpoint_path),
        "max_num_objects": _read_int_env("SAM31_MAX_NUM_OBJECTS", DEFAULT_MAX_NUM_OBJECTS),
        "multiplex_count": _read_int_env("SAM31_MULTIPLEX_COUNT", DEFAULT_MULTIPLEX_COUNT),
        "use_fa3": _read_bool_env("SAM31_USE_FA3", default=False),
        "use_rope_real": _read_bool_env("SAM31_USE_ROPE_REAL", default=DEFAULT_USE_ROPE_REAL),
        "compile": _read_bool_env("SAM31_COMPILE", default=False),
        "warm_up": _read_bool_env("SAM31_WARM_UP", default=False),
        "async_loading_frames": _read_bool_env("SAM31_ASYNC_LOADING_FRAMES", default=False),
    }
    if bpe_path is not None:
        kwargs["bpe_path"] = str(bpe_path)
    predictor = deps.build_sam3_multiplex_video_predictor(**kwargs)
    _patch_predictor_start_session(predictor)
    return predictor


def _patch_predictor_start_session(predictor: Any) -> None:
    """Filter stale ``init_state`` kwargs from the official SAM3.1 predictor.

    Some SAM3.1 checkouts route ``start_session`` through a shared base class
    that passes SAM3 video kwargs not accepted by the multiplex model. Patching
    the instance keeps the compatibility fix local to this wrapper.
    """

    if not hasattr(predictor, "model") or not hasattr(predictor.model, "init_state"):
        return

    valid_init_state_params = set(signature(predictor.model.init_state).parameters)

    def start_session(
        self: Any,
        resource_path: str,
        session_id: str | None = None,
        offload_video_to_cpu: bool = False,
        offload_state_to_cpu: bool = False,
    ) -> dict[str, str]:
        init_kwargs = {
            "resource_path": resource_path,
            "offload_video_to_cpu": offload_video_to_cpu,
            "offload_state_to_cpu": offload_state_to_cpu,
        }
        if hasattr(self, "async_loading_frames"):
            init_kwargs["async_loading_frames"] = self.async_loading_frames
        if hasattr(self, "video_loader_type"):
            init_kwargs["video_loader_type"] = self.video_loader_type

        filtered_kwargs = {
            key: value
            for key, value in init_kwargs.items()
            if key in valid_init_state_params
        }
        inference_state = self.model.init_state(**filtered_kwargs)

        if session_id is None:
            session_id = str(uuid.uuid4())
        self._all_inference_states[session_id] = {
            "state": inference_state,
            "session_id": session_id,
            "start_time": time.time(),
            "last_use_time": time.time(),
        }
        return {"session_id": session_id}

    predictor.start_session = MethodType(start_session, predictor)


def _resolve_checkpoint_path(model_path: Path) -> Path:
    """Resolve a SAM3.1 checkpoint path from a directory or direct file path."""

    if model_path.is_dir():
        checkpoint_path = model_path / DEFAULT_CHECKPOINT_NAME
    else:
        checkpoint_path = model_path
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"SAM3.1 checkpoint does not exist: {checkpoint_path}")
    return checkpoint_path


def _resolve_bpe_path(model_path: Path) -> Path | None:
    """Return an optional tokenizer BPE path if the local model directory has one."""

    if not model_path.is_dir():
        return None
    for name in ("bpe_simple_vocab_16e6.txt.gz", "bpe_simple_vocab_16e6.txt"):
        candidate = model_path / name
        if candidate.exists():
            return candidate
    return None


def _prepare_sam31_frame_dir(frame_paths: list[Path], sam31_frame_dir: Path) -> None:
    """Create a numeric frame directory with stable indices for SAM3.1."""

    sam31_frame_dir.mkdir(parents=True, exist_ok=True)
    for existing in sam31_frame_dir.iterdir():
        if existing.is_file() or existing.is_symlink():
            existing.unlink()

    for sequential_idx, source_path in enumerate(frame_paths):
        target_path = sam31_frame_dir / f"{sequential_idx}.jpg"
        try:
            target_path.symlink_to(source_path.resolve())
        except OSError:
            shutil.copy2(source_path, target_path)


def _collect_frame_paths(frame_dir: Path) -> list[Path]:
    """Collect extracted JPEG frames in numeric source-frame order."""

    if not frame_dir.is_dir():
        raise FileNotFoundError(f"Frame directory does not exist: {frame_dir}")
    frame_paths = [
        path for path in frame_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg"}
    ]
    frame_paths.sort(key=_extract_frame_index)
    if not frame_paths:
        raise FileNotFoundError(f"No JPEG frames found in: {frame_dir}")
    return frame_paths


def _extract_frame_index(frame_path: Path) -> int:
    """Extract an integer index from numeric or frame_XXXXXX names."""

    stem = frame_path.stem
    if stem.isdigit():
        return int(stem)
    suffix = stem.removeprefix("frame_")
    if stem.startswith("frame_") and suffix.isdigit():
        return int(suffix)
    raise ValueError(
        "Frame names must be numeric or use frame_000000.jpg format: "
        f"{frame_path.name}"
    )


def _normalize_text_prompt(text_prompt: str) -> str:
    """Normalize one SAM3.1 text prompt."""

    prompt = text_prompt.strip().lower()
    if not prompt:
        raise ValueError("text_prompt must not be empty.")
    return prompt if prompt.endswith(".") else f"{prompt}."


def _split_text_prompt(text_prompt: str) -> list[str]:
    """Split a period-separated prompt into SAM3.1 concept prompts."""

    prompt = _normalize_text_prompt(text_prompt)
    labels = [part.strip() for part in prompt.split(".") if part.strip()]
    if not labels:
        raise ValueError("text_prompt must contain at least one non-empty concept.")
    return labels


def load_sam31_prompt_boxes(
    path: Path | str | None,
) -> dict[str, dict[str, Any]]:
    """Load normalized first-frame box prompts keyed by text label."""

    if path is None:
        return {}
    prompt_path = Path(path)
    if not prompt_path.is_file():
        raise FileNotFoundError(f"SAM3.1 prompt-box file does not exist: {prompt_path}")
    payload = json.loads(prompt_path.read_text(encoding="utf-8"))
    raw_prompts = payload.get("prompts") if isinstance(payload, dict) else None
    if not isinstance(raw_prompts, dict):
        raise ValueError("SAM3.1 prompt-box JSON must contain a 'prompts' object.")

    prompts: dict[str, dict[str, Any]] = {}
    for raw_label, raw_prompt in raw_prompts.items():
        label = str(raw_label).strip().lower().strip(".")
        if not label or not isinstance(raw_prompt, dict):
            raise ValueError("Each SAM3.1 prompt-box entry must have a non-empty label and object value.")
        frame_index = int(raw_prompt.get("frame_index", 0))
        if frame_index != 0:
            raise ValueError(
                f"SAM3.1 box prompt for {label!r} must target sampled frame 0; got {frame_index}."
            )
        boxes = raw_prompt.get("bounding_boxes")
        if not isinstance(boxes, list) or not boxes:
            raise ValueError(f"SAM3.1 box prompt for {label!r} requires bounding_boxes.")
        normalized_boxes: list[list[float]] = []
        for box in boxes:
            if not isinstance(box, list) or len(box) != 4:
                raise ValueError(f"SAM3.1 box prompt for {label!r} must use normalized xywh boxes.")
            values = [float(value) for value in box]
            x, y, width, height = values
            if (
                x < 0.0
                or y < 0.0
                or width <= 0.0
                or height <= 0.0
                or x + width > 1.000001
                or y + height > 1.000001
            ):
                raise ValueError(f"SAM3.1 box prompt for {label!r} is outside normalized image bounds.")
            normalized_boxes.append(values)
        box_labels = raw_prompt.get("bounding_box_labels", [1] * len(normalized_boxes))
        if not isinstance(box_labels, list) or len(box_labels) != len(normalized_boxes):
            raise ValueError(f"SAM3.1 box labels for {label!r} must match bounding_boxes.")
        prompts[label] = {
            "frame_index": frame_index,
            "bounding_boxes": normalized_boxes,
            "bounding_box_labels": [int(value) for value in box_labels],
        }
    return prompts


def sam31_prompt_boxes_signature(prompts: dict[str, dict[str, Any]]) -> str:
    """Return a stable content signature for cache and resume validation."""

    encoded = json.dumps(prompts, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _save_mask_png(mask: Any, mask_path: Path, deps: SAM31Dependencies) -> None:
    """Save a binary mask as an 8-bit PNG file."""

    mask_path.parent.mkdir(parents=True, exist_ok=True)
    mask_array = deps.np.asarray(mask).squeeze()
    mask_png = (mask_array.astype("uint8") * 255)
    if not deps.cv2.imwrite(str(mask_path), mask_png):
        raise RuntimeError(f"Failed to write mask PNG: {mask_path}")


def _to_numpy(value: Any, deps: SAM31Dependencies) -> Any:
    """Convert tensor-like SAM3.1 values to NumPy arrays."""

    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        return value.numpy()
    return deps.np.asarray(value)


def _first_present(outputs: dict[str, Any], keys: tuple[str, ...]) -> Any:
    """Return the first non-None output value matching one of ``keys``."""

    for key in keys:
        if key in outputs and outputs[key] is not None:
            return outputs[key]
    return None


def _to_optional_float_list(value: Any, deps: SAM31Dependencies) -> list[float | None]:
    """Convert optional score arrays to plain Python floats."""

    if value is None:
        return []
    array = _to_numpy(value, deps=deps).reshape(-1)
    return [float(item) for item in array]


def _read_bool_env(key: str, default: bool) -> bool:
    """Read a boolean environment variable."""

    value = os.environ.get(key)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _read_int_env(key: str, default: int) -> int:
    """Read an integer environment variable."""

    value = os.environ.get(key)
    if value is None:
        return default
    return int(value)


def _read_float_env(key: str, default: float) -> float:
    """Read a float environment variable."""

    value = os.environ.get(key)
    if value is None:
        return default
    return float(value)


def _configure_file_logging(log_path: Path) -> None:
    """Attach a file logger for SAM3.1 wrapper diagnostics."""

    log_path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setLevel(logging.INFO)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    LOGGER.addHandler(handler)
