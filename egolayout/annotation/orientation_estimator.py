"""Estimate and transform masked-object headings using Orient-Anything V2."""

from __future__ import annotations

import importlib
import hashlib
import json
import logging
import sys
import types
from pathlib import Path
from typing import Any

from .orient_anything_coordinates import OA_TO_OPENCV_BASIS, rotation_oa_to_opencv

LOGGER = logging.getLogger(__name__)

DEFAULT_ORIENT_ANYTHING_REPO = "third_party/Orient-Anything-V2"
DEFAULT_ORIENT_ANYTHING_MODEL = "checkpoints/Orient-Anything-V2"
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
WORLD_DOWN = (0.0, 1.0, 0.0)
ORIENTATION_CACHE_VERSION = 2
_ORIENT_ANYTHING_TOP_LEVEL_MODULES = (
    "utils",
    "vggt",
    "vision_tower",
)


def run_orientation_estimation(
    objects_json_path: str | Path,
    tracks_json_path: str | Path,
    frame_dir: str | Path,
    mask_base_dir: str | Path,
    camera_pose_path: str | Path,
    output_path: str | Path,
    debug_output_path: str | Path | None = None,
    crop_output_dir: str | Path | None = None,
    cache_output_dir: str | Path | None = None,
    backend: str = "orient_anything",
    repo_path: str | Path = DEFAULT_ORIENT_ANYTHING_REPO,
    model_path: str | Path = DEFAULT_ORIENT_ANYTHING_MODEL,
    max_frames_per_object: int = 1,
    crop_padding: float = 0.25,
    front_axis: str = "+x",
    predictor: Any | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Append ``orientation_3d`` records to Stage 4 objects.

    Args:
        objects_json_path: Stage 4 ``objects.json``.
        tracks_json_path: Stage 3 ``tracks.json`` with mask paths.
        frame_dir: Extracted frame directory.
        mask_base_dir: Base directory used to resolve relative mask paths.
        camera_pose_path: ``camera_pose.npy`` from the active geometry backend.
        output_path: Path for ``objects_oriented.json``.
        debug_output_path: Optional detailed per-crop debug JSON.
        crop_output_dir: Optional directory for object crops and crop masks.
        backend: Orientation backend. Currently ``orient_anything``.
        repo_path: Local OrientAnything checkout.
        model_path: Local OrientAnything checkpoint path.
        max_frames_per_object: Number of high-area masks sampled per track.
        crop_padding: Fractional bbox padding before cropping.
        front_axis: Object-local front axis used when the backend returns a
            rotation matrix instead of a direct camera-frame forward vector.
        predictor: Optional injected predictor, mainly for tests.
        device: Optional device string passed to the OrientAnything adapter.

    Returns:
        dict[str, Any]: The enriched payload written to ``output_path``.

    Raises:
        FileNotFoundError, ImportError, ValueError: On missing inputs, missing
        backend adapter, invalid predictions, or invalid camera pose geometry.
    """

    front_axis = _normalize_axis_name(front_axis)
    _validate_parameters(
        backend=backend,
        max_frames_per_object=max_frames_per_object,
        crop_padding=crop_padding,
        front_axis=front_axis,
    )
    np, cv2 = _load_dependencies()

    objects_json_path = Path(objects_json_path)
    tracks_json_path = Path(tracks_json_path)
    frame_dir = Path(frame_dir)
    mask_base_dir = Path(mask_base_dir)
    camera_pose_path = Path(camera_pose_path)
    output_path = Path(output_path)
    debug_output_path = Path(debug_output_path) if debug_output_path is not None else None
    crop_output_dir = Path(crop_output_dir) if crop_output_dir is not None else output_path.parent / "orientation" / "crops"

    cache_output_dir = Path(cache_output_dir) if cache_output_dir is not None else crop_output_dir.parent / "cache"
    objects_payload = _load_objects_payload(objects_json_path)
    tracks = _load_tracks(tracks_json_path)
    tracks_by_id = {int(track["track_id"]): track for track in tracks}
    camera_pose = _normalize_camera_pose(np.load(camera_pose_path), np=np)
    frame_index_to_array_index = _build_frame_index_map(
        tracks=tracks,
        num_pose_frames=camera_pose.shape[0],
    )
    tracks_with_views = sum(bool(track.get("frames")) for track in tracks)
    if tracks_with_views:
        frame_paths = _collect_frame_paths(frame_dir)
    else:
        frame_paths = []
        LOGGER.warning(
            "No rendered orientation views are available for any of the %d tracks; "
            "orientations will be marked unavailable.",
            len(tracks),
        )
    if frame_paths and len(frame_paths) != camera_pose.shape[0]:
        LOGGER.warning(
            "Frame count (%d) does not match camera_pose count (%d); Stage 5 will use mapped array indices where possible.",
            len(frame_paths),
            camera_pose.shape[0],
        )

    active_predictor = predictor
    crop_output_dir.mkdir(parents=True, exist_ok=True)
    cache_output_dir.mkdir(parents=True, exist_ok=True)
    debug_tracks: list[dict[str, Any]] = []
    oriented_count = 0
    eligible_object_count = 0
    reused_cache_count = 0
    for obj in objects_payload.get("objects", []):
        track_id = int(obj["track_id"])
        label = str(obj.get("label", ""))
        track = tracks_by_id.get(track_id)
        if track is None:
            obj["orientation_3d"] = _orientation_failure("missing_track")
            debug_tracks.append(
                {
                    "track_id": track_id,
                    "label": label,
                    "observations": [],
                    "cache_status": "skipped",
                }
            )
            continue
        eligible_object_count += 1
        if not track.get("frames"):
            obj["orientation_3d"] = _orientation_failure("no_rendered_orientation_views")
            debug_tracks.append(
                {
                    "track_id": track_id,
                    "label": label,
                    "observations": [],
                    "cache_status": "skipped",
                    "skipped_reason": "no_rendered_orientation_views",
                }
            )
            continue
        cache_config = _orientation_cache_config(
            track=track,
            frame_paths=frame_paths,
            frame_index_to_array_index=frame_index_to_array_index,
            mask_base_dir=mask_base_dir,
            camera_pose_path=camera_pose_path,
            backend=backend,
            repo_path=Path(repo_path),
            model_path=Path(model_path),
            max_frames_per_object=max_frames_per_object,
            crop_padding=crop_padding,
            front_axis=front_axis,
            device=device,
        )
        cache_path = cache_output_dir / f"track_{track_id:06d}.json"
        cached = _load_orientation_cache(cache_path=cache_path, config=cache_config)
        if cached is not None:
            orientation, debug_track = cached
            debug_track["cache_status"] = "reused"
            obj["orientation_3d"] = orientation
            debug_tracks.append(debug_track)
            oriented_count += 1
            reused_cache_count += 1
            continue

        if active_predictor is None:
            active_predictor = _load_backend_predictor(
                backend=backend,
                repo_path=repo_path,
                model_path=model_path,
                device=device,
            )
        orientation, debug_track = _estimate_track_orientation(
            track=track,
            frame_dir=frame_dir,
            frame_paths=frame_paths,
            mask_base_dir=mask_base_dir,
            camera_pose=camera_pose,
            frame_index_to_array_index=frame_index_to_array_index,
            crop_output_dir=crop_output_dir,
            predictor=active_predictor,
            max_frames_per_object=max_frames_per_object,
            crop_padding=crop_padding,
            front_axis=front_axis,
            np=np,
            cv2=cv2,
        )
        debug_track["cache_status"] = "computed"
        obj["orientation_3d"] = orientation
        debug_tracks.append(debug_track)
        _write_orientation_cache(
            cache_path=cache_path,
            config=cache_config,
            orientation=orientation,
            debug_track=debug_track,
        )
        if orientation.get("available"):
            oriented_count += 1

    objects_payload["orientation_stage"] = {
        "backend": backend,
        "model_path": str(model_path),
        "repo_path": str(repo_path),
        "camera_pose": str(camera_pose_path),
        "tracks_json": str(tracks_json_path),
        "front_axis": front_axis,
        "oa_to_opencv_basis": [list(row) for row in OA_TO_OPENCV_BASIS],
        "max_frames_per_object": max_frames_per_object,
        "crop_padding": crop_padding,
        "cache_version": ORIENTATION_CACHE_VERSION,
        "cache_output_dir": str(cache_output_dir),
        "selection": "all_stage4_objects",
        "eligible_object_count": eligible_object_count,
        "reused_cache_count": reused_cache_count,
        "oriented_object_count": oriented_count,
        "tracks_with_orientation_views": tracks_with_views,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(objects_payload, file, indent=2)

    if debug_output_path is not None:
        debug_output_path.parent.mkdir(parents=True, exist_ok=True)
        with debug_output_path.open("w", encoding="utf-8") as file:
            json.dump(
                {
                    "tracks": debug_tracks,
                    "parameters": objects_payload["orientation_stage"],
                },
                file,
                indent=2,
            )

    LOGGER.info("Estimated orientation for %d/%d objects", oriented_count, len(objects_payload.get("objects", [])))
    return objects_payload


def _orientation_cache_config(
    *,
    track: dict[str, Any],
    frame_paths: list[Path],
    frame_index_to_array_index: dict[int, int],
    mask_base_dir: Path,
    camera_pose_path: Path,
    backend: str,
    repo_path: Path,
    model_path: Path,
    max_frames_per_object: int,
    crop_padding: float,
    front_axis: str,
    device: str | None,
) -> dict[str, Any]:
    frame_signatures: list[dict[str, Any]] = []
    for frame in track.get("frames", []):
        frame_index = int(frame["frame_index"])
        array_index = frame_index_to_array_index.get(frame_index)
        image_path = _find_frame_path(frame_paths, frame_index, array_index)
        frame_signatures.append(
            {
                "frame_index": frame_index,
                "mask": _path_signature(
                    _resolve_mask_path(mask_base_dir, frame["mask_path"])
                ),
                "image": _path_signature(image_path) if image_path is not None else None,
            }
        )
    return {
        "cache_version": ORIENTATION_CACHE_VERSION,
        "track_id": int(track["track_id"]),
        "label": str(track.get("label", "")),
        "frames": frame_signatures,
        "camera_pose": _path_signature(camera_pose_path),
        "backend": backend,
        "repo_adapter": _path_signature(Path(__file__).with_name("orient_anything_adapter.py")),
        "model": _path_signature(model_path),
        "max_frames_per_object": int(max_frames_per_object),
        "crop_padding": float(crop_padding),
        "front_axis": front_axis,
        "device": device,
    }


def _path_signature(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve(strict=False)
    if not resolved.exists():
        return {"path": str(resolved), "missing": True}
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "is_dir": resolved.is_dir(),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def _load_orientation_cache(
    *,
    cache_path: Path,
    config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    if not cache_path.is_file():
        return None
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    orientation = payload.get("orientation") if isinstance(payload, dict) else None
    debug_track = payload.get("debug_track") if isinstance(payload, dict) else None
    if (
        not isinstance(payload, dict)
        or payload.get("cache_version") != ORIENTATION_CACHE_VERSION
        or payload.get("config") != config
        or payload.get("completed") is not True
        or not isinstance(orientation, dict)
        or orientation.get("available") is not True
        or not isinstance(debug_track, dict)
    ):
        return None
    return orientation, debug_track


def _write_orientation_cache(
    *,
    cache_path: Path,
    config: dict[str, Any],
    orientation: dict[str, Any],
    debug_track: dict[str, Any],
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(
            {
                "cache_version": ORIENTATION_CACHE_VERSION,
                "config": config,
                "completed": orientation.get("available") is True,
                "orientation": orientation,
                "debug_track": debug_track,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _estimate_track_orientation(
    track: dict[str, Any],
    frame_dir: Path,
    frame_paths: list[Path],
    mask_base_dir: Path,
    camera_pose: Any,
    frame_index_to_array_index: dict[int, int],
    crop_output_dir: Path,
    predictor: Any,
    max_frames_per_object: int,
    crop_padding: float,
    front_axis: str,
    np: Any,
    cv2: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Estimate one track orientation by fusing crop-level predictions."""

    candidates = _select_frame_candidates(
        track=track,
        mask_base_dir=mask_base_dir,
        max_frames_per_object=max_frames_per_object,
        cv2=cv2,
    )
    observations: list[dict[str, Any]] = []
    weighted_vectors: list[Any] = []
    weights: list[float] = []
    for candidate in candidates:
        frame_index = int(candidate["frame_index"])
        try:
            array_index = frame_index_to_array_index[frame_index]
            frame_path = _resolve_frame_path(
                frame_dir=frame_dir,
                frame_paths=frame_paths,
                frame_index=frame_index,
                array_index=array_index,
            )
            crop = _write_crop_pair(
                frame_path=frame_path,
                mask_path=candidate["mask_path"],
                output_dir=crop_output_dir,
                track_id=int(track["track_id"]),
                frame_index=frame_index,
                padding=crop_padding,
                cv2=cv2,
            )
            prediction = _call_predictor(
                predictor=predictor,
                crop_path=crop["crop_path"],
                mask_path=crop["mask_path"],
                label=str(track.get("label", "")),
                track_id=int(track["track_id"]),
                frame_index=frame_index,
            )
            forward_camera, prediction_confidence = _prediction_to_forward_camera(
                prediction=prediction,
                front_axis=front_axis,
                np=np,
            )
            forward_world = _camera_direction_to_world(
                direction_camera=forward_camera,
                camera_pose=camera_pose[array_index],
                np=np,
            )
            horizontal_world = _project_to_horizontal(direction=forward_world, np=np)
            weight = max(0.0, float(prediction_confidence)) * max(1.0, float(candidate["mask_area"]))
            if weight <= 0.0:
                weight = 1.0
            observations.append(
                {
                    "frame_index": frame_index,
                    "mask_area": int(candidate["mask_area"]),
                    "crop_path": str(crop["crop_path"]),
                    "mask_path": str(crop["mask_path"]),
                    "forward_camera": _to_float_list(forward_camera),
                    "forward_world": _to_float_list(horizontal_world),
                    "confidence": float(prediction_confidence),
                    "weight": float(weight),
                    "skipped_reason": None,
                }
            )
            weighted_vectors.append(horizontal_world)
            weights.append(weight)
        except Exception as exc:
            observations.append(
                {
                    "frame_index": frame_index,
                    "mask_area": int(candidate["mask_area"]),
                    "crop_path": None,
                    "mask_path": str(candidate["mask_path"]),
                    "forward_camera": None,
                    "forward_world": None,
                    "confidence": None,
                    "weight": None,
                    "skipped_reason": str(exc),
                }
            )

    debug_track = {
        "track_id": int(track["track_id"]),
        "label": str(track.get("label", "")),
        "observations": observations,
    }
    if not weighted_vectors:
        return _orientation_failure("no_valid_orientation_observations"), debug_track

    fused_forward, consistency = _fuse_directions(
        directions=weighted_vectors,
        weights=weights,
        np=np,
    )
    right = _normalize(np.cross(np.asarray(WORLD_DOWN, dtype=float), fused_forward), np=np)
    confidence_values = [
        float(item["confidence"])
        for item in observations
        if item.get("confidence") is not None
    ]
    mean_model_confidence = float(np.mean(confidence_values)) if confidence_values else 0.0
    orientation = {
        "available": True,
        "source": "orient_anything",
        "frame": "world",
        "forward": _to_float_list(fused_forward),
        "right": _to_float_list(right),
        "down": [float(value) for value in WORLD_DOWN],
        "confidence": float(max(0.0, min(1.0, mean_model_confidence * consistency))),
        "consistency": float(consistency),
        "num_observations": len(weighted_vectors),
        "front_axis": front_axis,
    }
    return orientation, debug_track


def _load_backend_predictor(
    backend: str,
    repo_path: str | Path,
    model_path: str | Path,
    device: str | None,
) -> Any:
    """Load the requested orientation predictor."""

    if backend != "orient_anything":
        raise ValueError(f"Unsupported orientation backend: {backend}")
    return _load_orient_anything_predictor(
        repo_path=repo_path,
        model_path=model_path,
        device=device,
    )


def _load_orient_anything_predictor(
    repo_path: str | Path,
    model_path: str | Path,
    device: str | None,
) -> Any:
    """Load a local OrientAnything adapter without hard-coding official APIs."""

    repo_path = Path(repo_path)
    if not (repo_path / "vision_tower.py").is_file():
        raise FileNotFoundError(f"Orient-Anything-V2 checkout is missing: {repo_path}")
    _prepare_orient_anything_imports(repo_path.resolve())
    from .orient_anything_adapter import build_predictor

    return build_predictor(model_path=str(model_path), device=device)


def _prepare_orient_anything_imports(repo_path: Path) -> None:
    """Remove incompatible top-level modules before loading OA vendored code."""

    repo_text = str(repo_path)
    if repo_text in sys.path:
        sys.path.remove(repo_text)
    sys.path.insert(0, repo_text)

    for root_name in _ORIENT_ANYTHING_TOP_LEVEL_MODULES:
        loaded = [
            name
            for name in sys.modules
            if name == root_name or name.startswith(f"{root_name}.")
        ]
        if loaded and not all(
            _module_is_from_repo(sys.modules[name], repo_path) for name in loaded
        ):
            for name in loaded:
                sys.modules.pop(name, None)
    utils_dir = repo_path / "utils"
    if utils_dir.is_dir():
        utils_package = types.ModuleType("utils")
        utils_package.__package__ = "utils"
        utils_package.__path__ = [str(utils_dir)]
        sys.modules["utils"] = utils_package
    importlib.invalidate_caches()


def _module_is_from_repo(module: Any, repo_path: Path) -> bool:
    candidates: list[Path] = []
    module_file = getattr(module, "__file__", None)
    if module_file:
        candidates.append(Path(module_file).resolve())
    for module_path in getattr(module, "__path__", ()):
        candidates.append(Path(module_path).resolve())
    return bool(candidates) and all(
        candidate == repo_path or repo_path in candidate.parents
        for candidate in candidates
    )


def _call_predictor(
    predictor: Any,
    crop_path: Path,
    mask_path: Path,
    label: str,
    track_id: int,
    frame_index: int,
) -> dict[str, Any]:
    """Call predictor with a small set of supported adapter signatures."""

    target = predictor.predict if hasattr(predictor, "predict") else predictor
    if not callable(target):
        raise TypeError("OrientAnything predictor must be callable or expose predict().")

    attempts = (
        lambda: target(
            crop_path=str(crop_path),
            mask_path=str(mask_path),
            label=label,
            track_id=track_id,
            frame_index=frame_index,
        ),
        lambda: target(image_path=str(crop_path), mask_path=str(mask_path), label=label),
        lambda: target(str(crop_path), str(mask_path), label),
        lambda: target(str(crop_path), str(mask_path)),
    )
    errors: list[TypeError] = []
    for attempt in attempts:
        try:
            result = attempt()
            if not isinstance(result, dict):
                raise TypeError("OrientAnything predictor must return a dictionary.")
            return result
        except TypeError as exc:
            errors.append(exc)
    raise TypeError(
        "OrientAnything predictor call failed for all supported signatures."
    ) from errors[-1]


def _prediction_to_forward_camera(
    prediction: dict[str, Any],
    front_axis: str,
    np: Any,
) -> tuple[Any, float]:
    """Convert a backend prediction into a camera-frame forward vector."""

    confidence = float(prediction.get("confidence", prediction.get("score", 1.0)))
    if "forward_camera" in prediction:
        return _normalize_vector_field(prediction["forward_camera"], name="forward_camera", np=np), confidence

    if "rotation_matrix" in prediction:
        rotation = np.asarray(prediction["rotation_matrix"], dtype=float)
        if rotation.shape != (3, 3):
            raise ValueError("rotation_matrix must have shape [3,3].")
        rotation_camera = rotation_oa_to_opencv(rotation, np=np)
        forward = rotation_camera @ _axis_to_vector(front_axis, np=np)
        return _normalize(forward, np=np), confidence

    raise ValueError("OrientAnything prediction must contain forward_camera or rotation_matrix.")


def _camera_direction_to_world(direction_camera: Any, camera_pose: Any, np: Any) -> Any:
    """Convert a direction vector from OpenCV camera coordinates to world."""

    rotation_world_to_camera = np.asarray(camera_pose[:3, :3], dtype=float)
    direction_world = rotation_world_to_camera.T @ np.asarray(direction_camera, dtype=float)
    return _normalize(direction_world, np=np)


def _project_to_horizontal(direction: Any, np: Any) -> Any:
    """Project a direction onto the XZ plane of the current gravity-aligned world."""

    horizontal = np.asarray(direction, dtype=float).copy()
    horizontal[1] = 0.0
    return _normalize(horizontal, np=np)


def _fuse_directions(directions: list[Any], weights: list[float], np: Any) -> tuple[Any, float]:
    """Fuse unit directions while preserving front/back sign."""

    normalized = [_normalize(direction, np=np) for direction in directions]
    weight_array = np.asarray(weights, dtype=float)
    direction_array = np.stack(normalized, axis=0)
    weighted = np.sum(direction_array * weight_array[:, None], axis=0)
    weighted_norm = float(np.linalg.norm(weighted))
    if weighted_norm < 1e-8:
        best_index = int(np.argmax(weight_array))
        fused = direction_array[best_index]
        consistency = 0.0
    else:
        fused = weighted / weighted_norm
        dots = np.clip(direction_array @ fused, -1.0, 1.0)
        agreement = (dots + 1.0) / 2.0
        consistency = float(np.average(agreement, weights=weight_array))
    return fused, float(max(0.0, min(1.0, consistency)))


def _select_frame_candidates(
    track: dict[str, Any],
    mask_base_dir: Path,
    max_frames_per_object: int,
    cv2: Any,
) -> list[dict[str, Any]]:
    """Select high-area mask frames for orientation inference."""

    candidates: list[dict[str, Any]] = []
    for frame in track.get("frames", []):
        mask_path = _resolve_mask_path(mask_base_dir=mask_base_dir, mask_path=frame["mask_path"])
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Failed to read mask image: {mask_path}")
        mask_area = int((mask > 0).sum())
        if mask_area <= 0:
            continue
        candidates.append(
            {
                "frame_index": int(frame["frame_index"]),
                "mask_path": mask_path,
                "mask_area": mask_area,
            }
        )
    candidates.sort(key=lambda item: (-int(item["mask_area"]), int(item["frame_index"])))
    return candidates[:max_frames_per_object]


def _write_crop_pair(
    frame_path: Path,
    mask_path: Path,
    output_dir: Path,
    track_id: int,
    frame_index: int,
    padding: float,
    cv2: Any,
) -> dict[str, Path]:
    """Write an RGB object crop and aligned binary crop mask."""

    image = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to read frame image: {frame_path}")
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Failed to read mask image: {mask_path}")
    if mask.shape[:2] != image.shape[:2]:
        mask = cv2.resize(
            mask,
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    ys, xs = (mask > 0).nonzero()
    if len(xs) == 0 or len(ys) == 0:
        raise ValueError(f"Mask has no foreground pixels: {mask_path}")

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    width = x1 - x0
    height = y1 - y0
    pad_x = int(round(width * padding))
    pad_y = int(round(height * padding))
    x0 = max(0, x0 - pad_x)
    y0 = max(0, y0 - pad_y)
    x1 = min(image.shape[1], x1 + pad_x)
    y1 = min(image.shape[0], y1 + pad_y)

    crop_image = image[y0:y1, x0:x1]
    crop_mask = mask[y0:y1, x0:x1]
    track_dir = output_dir / f"track_{track_id:06d}"
    track_dir.mkdir(parents=True, exist_ok=True)
    crop_path = track_dir / f"frame_{frame_index:06d}_crop.png"
    crop_mask_path = track_dir / f"frame_{frame_index:06d}_mask.png"
    cv2.imwrite(str(crop_path), crop_image)
    cv2.imwrite(str(crop_mask_path), (crop_mask > 0).astype("uint8") * 255)
    return {"crop_path": crop_path, "mask_path": crop_mask_path}


def _resolve_frame_path(
    frame_dir: Path,
    frame_paths: list[Path],
    frame_index: int,
    array_index: int,
) -> Path:
    """Resolve an RGB frame using the geometry array index first."""

    resolved = _find_frame_path(frame_paths, frame_index, array_index)
    if resolved is not None:
        return resolved
    raise FileNotFoundError(
        f"Frame image does not exist for frame_index={frame_index}, array_index={array_index} in {frame_dir}"
    )


def _find_frame_path(
    frame_paths: list[Path],
    frame_index: int,
    array_index: int | None,
) -> Path | None:
    """Prefer an exact source-frame filename before geometry-order fallback."""

    expected_stem = f"frame_{frame_index:06d}"
    for path in frame_paths:
        if path.stem == expected_stem:
            return path
    if array_index is not None and 0 <= array_index < len(frame_paths):
        return frame_paths[array_index]
    return None


def _collect_frame_paths(frame_dir: Path) -> list[Path]:
    """Collect extracted RGB frame paths in geometry array order."""

    frame_paths = sorted(
        path
        for path in frame_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not frame_paths:
        raise FileNotFoundError(f"No frame images found in {frame_dir}")
    return frame_paths


def _load_objects_payload(objects_json_path: Path) -> dict[str, Any]:
    if not objects_json_path.exists():
        raise FileNotFoundError(f"objects.json does not exist: {objects_json_path}")
    with objects_json_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload.get("objects"), list):
        raise ValueError("objects.json must contain a top-level 'objects' list.")
    for obj in payload["objects"]:
        if "track_id" not in obj:
            raise ValueError("Each object must contain track_id.")
    return payload


def _load_tracks(tracks_json_path: Path) -> list[dict[str, Any]]:
    if not tracks_json_path.exists():
        raise FileNotFoundError(f"tracks.json does not exist: {tracks_json_path}")
    with tracks_json_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    tracks = payload.get("tracks")
    if not isinstance(tracks, list):
        raise ValueError("tracks.json must contain a top-level 'tracks' list.")
    for track in tracks:
        if "track_id" not in track:
            raise ValueError("Each track must contain track_id.")
        if not isinstance(track.get("frames", []), list):
            raise ValueError("Each track must contain a frames list.")
        for frame in track.get("frames", []):
            if "frame_index" not in frame or "mask_path" not in frame:
                raise ValueError("Each track frame must contain frame_index and mask_path.")
    return tracks


def _build_frame_index_map(tracks: list[dict[str, Any]], num_pose_frames: int) -> dict[int, int]:
    frame_indices = sorted(
        {
            int(frame["frame_index"])
            for track in tracks
            for frame in track.get("frames", [])
        }
    )
    if not frame_indices:
        return {}
    if frame_indices[-1] < num_pose_frames:
        return {frame_index: frame_index for frame_index in frame_indices}
    if len(frame_indices) == num_pose_frames:
        return {
            frame_index: array_index
            for array_index, frame_index in enumerate(frame_indices)
        }
    raise ValueError(
        "Cannot map tracks.json frame_index values to camera_pose frames. "
        f"Found frame indices {frame_indices[:5]}... with {num_pose_frames} camera poses."
    )


def _normalize_camera_pose(camera_pose: Any, np: Any) -> Any:
    pose = np.asarray(camera_pose)
    if pose.ndim == 4 and pose.shape[0] == 1:
        pose = pose[0]
    if pose.ndim != 3:
        raise ValueError(f"camera_pose must have shape [N,3,4] or [N,4,4], got {camera_pose.shape}")
    if pose.shape[1:] == (4, 4):
        return pose.astype(float)
    if pose.shape[1:] == (3, 4):
        normalized = np.tile(np.eye(4), (pose.shape[0], 1, 1)).astype(float)
        normalized[:, :3, :4] = pose
        return normalized
    raise ValueError(f"camera_pose must have shape [N,3,4] or [N,4,4], got {camera_pose.shape}")


def _resolve_mask_path(mask_base_dir: Path, mask_path: str | Path) -> Path:
    path = Path(mask_path)
    if path.is_absolute():
        return path
    return mask_base_dir / path


def _axis_to_vector(axis: str, np: Any) -> Any:
    axis = _normalize_axis_name(axis)
    sign = -1.0 if axis.startswith("-") else 1.0
    name = axis[-1].lower()
    if name == "x":
        return np.asarray([sign, 0.0, 0.0], dtype=float)
    if name == "y":
        return np.asarray([0.0, sign, 0.0], dtype=float)
    if name == "z":
        return np.asarray([0.0, 0.0, sign], dtype=float)
    raise ValueError(f"Unsupported axis: {axis}")


def _normalize_axis_name(axis: str) -> str:
    aliases = {
        "x": "+x",
        "y": "+y",
        "z": "+z",
        "pos_x": "+x",
        "pos_y": "+y",
        "pos_z": "+z",
        "neg_x": "-x",
        "neg_y": "-y",
        "neg_z": "-z",
    }
    return aliases.get(axis, axis)


def _normalize_vector_field(value: Any, name: str, np: Any) -> Any:
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,):
        raise ValueError(f"{name} must be a 3-vector.")
    return _normalize(vector, np=np)


def _normalize(vector: Any, np: Any) -> Any:
    vector = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("Cannot normalize a zero or non-finite direction vector.")
    return vector / norm


def _orientation_failure(reason: str) -> dict[str, Any]:
    return {
        "available": False,
        "reason": reason,
    }


def _validate_parameters(
    backend: str,
    max_frames_per_object: int,
    crop_padding: float,
    front_axis: str,
) -> None:
    if backend != "orient_anything":
        raise ValueError("--orientation_backend currently supports only orient_anything.")
    if max_frames_per_object < 1:
        raise ValueError("--orientation_max_frames must be greater than or equal to 1.")
    if crop_padding < 0.0:
        raise ValueError("--orientation_crop_padding must be greater than or equal to 0.")
    if front_axis not in {"+x", "-x", "+y", "-y", "+z", "-z"}:
        raise ValueError(
            "--orientation_front_axis must be one of +x,-x,+y,-y,+z,-z "
            "or pos_x/neg_x aliases."
        )


def _load_dependencies() -> tuple[Any, Any]:
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise ImportError("Stage 5 orientation estimation requires numpy and opencv-python.") from exc
    return np, cv2


def _to_float_list(values: Any) -> list[float]:
    return [float(value) for value in values]
