"""Estimate 3D object centers from mask tracks and VGGT point maps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


BBOX_RADIAL_KEEP_PERCENTILE = 95.0
BBOX_LOWER_COORDINATE_PERCENTILE = 2.0
BBOX_UPPER_COORDINATE_PERCENTILE = 98.0
BBOX_MIN_POINTS_FOR_ROBUST_FILTER = 20
BBOX_FILTER_VERSION = 2
BBOX_NMS_SAME_LABEL_IOU_THRESHOLD = 0.50
BBOX_NMS_CROSS_LABEL_IOU_THRESHOLD = 0.85
BBOX_NMS_MASK_IOU_THRESHOLD = 0.80
BBOX_NMS_MASK_MIN_COMMON_FRAMES = 2
BBOX_NMS_MASK_MAX_SAMPLED_FRAMES = 7
BBOX_NMS_MASK_MIN_3D_IOU = 0.05


OBJECT_FILTER_VERSION = 1
DEFAULT_MIN_TRACK_FRAMES = 1
DEFAULT_SHORT_TRACK_MIN_SCORE = 0.75
DEFAULT_SHORT_TRACK_MIN_POINTS = 1000

def run_object_center(
    tracks_json_path: str | Path,
    point_map_path: str | Path,
    point_conf_path: str | Path,
    output_path: str | Path,
    debug_output_path: str | Path | None = None,
    mask_base_dir: str | Path | None = None,
    min_mask_area: int = 100,
    min_point_conf: float = 0.0,
    outlier_mad_scale: float = 10.0,
    min_track_frames: int = DEFAULT_MIN_TRACK_FRAMES,
    short_track_min_score: float = DEFAULT_SHORT_TRACK_MIN_SCORE,
    short_track_min_points: int = DEFAULT_SHORT_TRACK_MIN_POINTS,
    label_confidences: dict[str, float] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Compute 3D object centers from 2D tracks and VGGT point maps.
    Args:
        tracks_json_path (str | Path): Path to ``tracks.json`` produced by the
            Grounded-SAM-2 wrapper.
        point_map_path (str | Path): Path to ``point_map.npy`` produced by the
            VGGT wrapper. The expected shape is ``[N,H,W,3]``.
        point_conf_path (str | Path): Path to ``point_conf.npy`` produced by the
            VGGT wrapper. The expected shape is ``[N,H,W]``.
        output_path (str | Path): Path where ``objects.json`` will be written.
        debug_output_path (str | Path | None): Optional path where per-frame
            debug information will be written.
        mask_base_dir (str | Path | None): Base directory for resolving
            relative mask paths from ``tracks.json``. If omitted, mask paths
            are resolved relative to the directory containing ``tracks.json``.
        min_mask_area (int): Minimum non-zero mask area at point-map resolution.
            Frames with smaller masks are skipped.
        min_point_conf (float): Minimum VGGT point confidence required
            for a masked point to be used.
        outlier_mad_scale (float): Robust outlier cutoff measured in median
            absolute deviations from the per-frame median point.

    Returns:
        dict[str, list[dict[str, Any]]]: Object payload with the shape
        ``{"objects": [...]}``. The same payload is saved to
        ``objects.json``.

    Raises:
        FileNotFoundError: Raised when input JSON, ``.npy`` files, or referenced
            mask images are missing.
        ImportError: Raised when ``numpy`` or OpenCV is unavailable.
        ValueError: Raised when input shapes, thresholds, masks, or frame index
            mapping are invalid.

    Notes:
        The implementation intentionally uses medians for object centers. It does
        not use means, does not smooth tracks, does not fill missing masks, and
        computes the default 3D bounding box from the same filtered point set.
    """

    return estimate_object_centers(
        tracks_json_path=tracks_json_path,
        point_map_path=point_map_path,
        point_conf_path=point_conf_path,
        output_path=output_path,
        debug_output_path=debug_output_path,
        mask_base_dir=mask_base_dir,
        min_mask_area=min_mask_area,
        min_point_conf=min_point_conf,
        outlier_mad_scale=outlier_mad_scale,
        min_track_frames=min_track_frames,
        short_track_min_score=short_track_min_score,
        short_track_min_points=short_track_min_points,
        label_confidences=label_confidences,
    )


def estimate_object_centers(
    tracks_json_path: str | Path,
    point_map_path: str | Path,
    point_conf_path: str | Path,
    output_path: str | Path,
    debug_output_path: str | Path | None = None,
    mask_base_dir: str | Path | None = None,
    min_mask_area: int = 100,
    min_point_conf: float = 0.0,
    outlier_mad_scale: float = 10.0,
    min_track_frames: int = DEFAULT_MIN_TRACK_FRAMES,
    short_track_min_score: float = DEFAULT_SHORT_TRACK_MIN_SCORE,
    short_track_min_points: int = DEFAULT_SHORT_TRACK_MIN_POINTS,
    label_confidences: dict[str, float] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Estimate per-object 3D centers and save ``objects.json``.

    Args:
        tracks_json_path (str | Path): Path to ``tracks.json``. Each track is
            expected to contain ``track_id``, ``label``, and ``frames`` entries
            with ``frame_index`` and ``mask_path``.
        point_map_path (str | Path): Path to VGGT ``point_map.npy`` with shape
            ``[N,H,W,3]``.
        point_conf_path (str | Path): Path to VGGT ``point_conf.npy`` with
            shape ``[N,H,W]``.
        output_path (str | Path): Path where ``objects.json`` is saved.
        debug_output_path (str | Path | None): Optional path where debug
            records are saved.
        mask_base_dir (str | Path | None): Optional base directory for mask
            paths. Defaults to ``tracks_json_path.parent``.
        min_mask_area (int): Minimum mask area at point-map resolution.
        min_point_conf (float): Minimum confidence for keeping a point.
        outlier_mad_scale (float): Median absolute deviation multiplier used
            to remove extreme outlier points inside each frame mask.

    Returns:
        dict[str, list[dict[str, Any]]]: Payload written to ``objects.json``.
        Each object contains ``track_id``, ``label``, ``center_3d``,
        ``bbox_3d``, ``num_frames_used``, ``num_points_used``,
        ``confidence``, ``mean_score``, and ``median_point_conf``.

    Processing:
        For each track, the function iterates all frame masks, selects the
        corresponding VGGT points inside the mask, filters low-confidence and
        non-finite points, removes extreme outliers, computes a per-frame
        median center, and finally computes the multi-frame median center.

    Notes:
        No mean aggregation is used anywhere in this function.
    """

    _validate_parameters(
        min_mask_area=min_mask_area,
        min_point_conf=min_point_conf,
        outlier_mad_scale=outlier_mad_scale,
        min_track_frames=min_track_frames,
        short_track_min_score=short_track_min_score,
        short_track_min_points=short_track_min_points,
    )
    np, cv2 = _load_dependencies()

    tracks_json_path = Path(tracks_json_path)
    point_map_path = Path(point_map_path)
    point_conf_path = Path(point_conf_path)
    output_path = Path(output_path)
    debug_output_path = Path(debug_output_path) if debug_output_path is not None else None
    mask_base_dir = Path(mask_base_dir) if mask_base_dir is not None else tracks_json_path.parent
    normalized_label_confidences = {
        _normalize_label_key(label): float(confidence)
        for label, confidence in (label_confidences or {}).items()
    }

    tracks = _load_tracks(tracks_json_path)
    point_map = np.load(point_map_path)
    point_conf = np.load(point_conf_path)
    _validate_point_shapes(point_map=point_map, point_conf=point_conf)

    frame_index_to_array_index = _build_frame_index_map(
        tracks=tracks,
        num_point_frames=point_map.shape[0],
    )

    objects: list[dict[str, Any]] = []
    debug_tracks: list[dict[str, Any]] = []
    for track in tracks:
        object_record, debug_track = _estimate_single_track_center(
            track=track,
            point_map=point_map,
            point_conf=point_conf,
            frame_index_to_array_index=frame_index_to_array_index,
            mask_base_dir=mask_base_dir,
            min_mask_area=min_mask_area,
            min_point_conf=min_point_conf,
            outlier_mad_scale=outlier_mad_scale,
            np=np,
            cv2=cv2,
        )
        debug_tracks.append(debug_track)
        if object_record is not None:
            label_key = _normalize_label_key(object_record.get("label", ""))
            if label_key in normalized_label_confidences:
                object_record["tagger_confidence"] = normalized_label_confidences[label_key]
            objects.append(object_record)

    objects, track_quality_debug = _filter_weak_track_objects(
        objects=objects,
        min_track_frames=min_track_frames,
        short_track_min_score=short_track_min_score,
        short_track_min_points=short_track_min_points,
    )
    objects, bbox_filter_debug = _filter_overlapping_objects(
        objects=objects,
        np=np,
        tracks_by_id={int(track["track_id"]): track for track in tracks},
        mask_base_dir=mask_base_dir,
        cv2=cv2,
    )
    _assign_point_count_confidence(objects)

    payload = {
        "coordinate_system": "first_camera_reference_frame",
        "source": {
            "tracks_json": str(tracks_json_path),
            "point_map": str(point_map_path),
            "point_conf": str(point_conf_path),
        },
        "track_quality_filter": {
            key: value
            for key, value in track_quality_debug.items()
            if key != "removals"
        },
        "bbox_filter": {
            key: value
            for key, value in bbox_filter_debug.items()
            if key != "suppressions"
        },
        "objects": objects,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)

    if debug_output_path is not None:
        debug_payload = {
            "tracks": debug_tracks,
            "parameters": {
                "min_mask_area": min_mask_area,
                "min_point_conf": min_point_conf,
                "outlier_mad_scale": outlier_mad_scale,
                "object_filter_version": OBJECT_FILTER_VERSION,
                "min_track_frames": min_track_frames,
                "short_track_min_score": short_track_min_score,
                "short_track_min_points": short_track_min_points,
                "bbox_filter_version": BBOX_FILTER_VERSION,
                "bbox_nms_same_label_iou_threshold": BBOX_NMS_SAME_LABEL_IOU_THRESHOLD,
                "bbox_nms_cross_label_iou_threshold": BBOX_NMS_CROSS_LABEL_IOU_THRESHOLD,
                "bbox_nms_mask_iou_threshold": BBOX_NMS_MASK_IOU_THRESHOLD,
                "bbox_nms_mask_min_common_frames": BBOX_NMS_MASK_MIN_COMMON_FRAMES,
                "bbox_nms_mask_max_sampled_frames": BBOX_NMS_MASK_MAX_SAMPLED_FRAMES,
                "bbox_nms_mask_min_3d_iou": BBOX_NMS_MASK_MIN_3D_IOU,
                "tagger_label_confidences": normalized_label_confidences,
            },
            "track_quality_filter": track_quality_debug,
            "bbox_filter": bbox_filter_debug,
        }
        debug_output_path.parent.mkdir(parents=True, exist_ok=True)
        with debug_output_path.open("w", encoding="utf-8") as file:
            json.dump(debug_payload, file, indent=2)

    return payload


def _assign_point_count_confidence(objects: list[dict[str, Any]]) -> None:
    """Assign relative confidence from valid 3D point counts within each label."""

    max_points_by_label: dict[str, int] = {}
    for obj in objects:
        label = str(obj.get("label", ""))
        point_count = int(obj.get("num_points_used", 0))
        max_points_by_label[label] = max(max_points_by_label.get(label, 0), point_count)

    for obj in objects:
        label = str(obj.get("label", ""))
        max_points = max_points_by_label.get(label, 0)
        if max_points <= 0:
            obj["confidence"] = 0.0
            continue
        point_count = int(obj.get("num_points_used", 0))
        obj["confidence"] = float(point_count / max_points)


def _filter_weak_track_objects(
    *,
    objects: list[dict[str, Any]],
    min_track_frames: int,
    short_track_min_score: float,
    short_track_min_points: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Drop weak short tracks while retaining strong transient objects."""

    kept: list[dict[str, Any]] = []
    removals: list[dict[str, Any]] = []
    for obj in objects:
        num_frames = int(obj.get("num_frames_used", 0))
        score = obj.get("mean_score")
        num_points = int(obj.get("num_points_used", 0))
        strong_short_track = (
            score is not None
            and float(score) >= short_track_min_score
            and num_points >= short_track_min_points
        )
        if num_frames >= min_track_frames:
            kept.append(obj)
            continue
        if strong_short_track:
            kept.append(obj)
            continue
        removals.append(
            {
                "track_id": int(obj["track_id"]),
                "label": str(obj.get("label", "")),
                "num_frames_used": num_frames,
                "mean_score": score,
                "num_points_used": num_points,
                "reason": "too_few_frames_without_strong_short_track_evidence",
            }
        )

    kept.sort(key=lambda obj: int(obj["track_id"]))
    return kept, {
        "enabled": min_track_frames > 1,
        "version": OBJECT_FILTER_VERSION,
        "min_track_frames": int(min_track_frames),
        "short_track_min_score": float(short_track_min_score),
        "short_track_min_points": int(short_track_min_points),
        "input_object_count": len(objects),
        "kept_object_count": len(kept),
        "removed_object_count": len(removals),
        "removals": removals,
    }


def _filter_overlapping_objects(
    objects: list[dict[str, Any]],
    np: Any,
    same_label_iou_threshold: float = BBOX_NMS_SAME_LABEL_IOU_THRESHOLD,
    cross_label_iou_threshold: float = BBOX_NMS_CROSS_LABEL_IOU_THRESHOLD,
    tracks_by_id: dict[int, dict[str, Any]] | None = None,
    mask_base_dir: Path | None = None,
    cv2: Any | None = None,
    mask_iou_threshold: float = BBOX_NMS_MASK_IOU_THRESHOLD,
    mask_min_common_frames: int = BBOX_NMS_MASK_MIN_COMMON_FRAMES,
    mask_max_sampled_frames: int = BBOX_NMS_MASK_MAX_SAMPLED_FRAMES,
    mask_min_3d_iou: float = BBOX_NMS_MASK_MIN_3D_IOU,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Suppress duplicate boxes using 3D overlap and repeated 2D mask agreement."""

    ranked = sorted(objects, key=_bbox_filter_priority, reverse=True)
    kept: list[dict[str, Any]] = []
    suppressions: list[dict[str, Any]] = []
    mask_evidence_enabled = (
        tracks_by_id is not None and mask_base_dir is not None and cv2 is not None
    )
    for candidate in ranked:
        candidate_label = _normalize_label_key(candidate.get("label", ""))
        conflicts: list[dict[str, Any]] = []
        for retained in kept:
            retained_label = _normalize_label_key(retained.get("label", ""))
            same_label = candidate_label == retained_label
            threshold = (
                same_label_iou_threshold if same_label else cross_label_iou_threshold
            )
            iou = _aabb_iou(candidate, retained, np=np)
            mask_overlap = None
            mask_duplicate = False
            if mask_evidence_enabled and iou >= mask_min_3d_iou:
                candidate_track = tracks_by_id.get(int(candidate["track_id"]))
                retained_track = tracks_by_id.get(int(retained["track_id"]))
                if candidate_track is not None and retained_track is not None:
                    mask_overlap = _track_mask_overlap(
                        left_track=candidate_track,
                        right_track=retained_track,
                        mask_base_dir=mask_base_dir,
                        max_sampled_frames=mask_max_sampled_frames,
                        np=np,
                        cv2=cv2,
                    )
                    mask_duplicate = (
                        mask_overlap["num_evaluated_frames"] >= mask_min_common_frames
                        and mask_overlap["median_iou"] >= mask_iou_threshold
                    )
            if iou >= threshold or mask_duplicate:
                conflicts.append(
                    {
                        "retained": retained,
                        "iou_3d": float(iou),
                        "threshold": float(threshold),
                        "match_type": (
                            ("same_label" if same_label else "cross_label")
                            if iou >= threshold
                            else (
                                "mask_duplicate_same_label"
                                if same_label
                                else "mask_duplicate_cross_label"
                            )
                        ),
                        "mask_overlap": mask_overlap,
                    }
                )
        if not conflicts:
            kept.append(candidate)
            continue

        conflict = max(
            conflicts,
            key=lambda item: (
                float((item["mask_overlap"] or {}).get("median_iou", 0.0)),
                float(item["iou_3d"]),
            ),
        )
        retained = conflict["retained"]
        mask_overlap = conflict["mask_overlap"] or {
            "num_common_frames": 0,
            "num_evaluated_frames": 0,
            "max_iou": 0.0,
            "median_iou": 0.0,
        }
        suppressions.append(
            {
                "removed_track_id": int(candidate["track_id"]),
                "removed_label": str(candidate.get("label", "")),
                "kept_track_id": int(retained["track_id"]),
                "kept_label": str(retained.get("label", "")),
                "match_type": conflict["match_type"],
                "iou_3d": float(conflict["iou_3d"]),
                "threshold": float(conflict["threshold"]),
                "mask_num_common_frames": int(mask_overlap["num_common_frames"]),
                "mask_num_evaluated_frames": int(mask_overlap["num_evaluated_frames"]),
                "mask_iou_max": float(mask_overlap["max_iou"]),
                "mask_iou_median": float(mask_overlap["median_iou"]),
            }
        )

    kept.sort(key=lambda obj: int(obj["track_id"]))
    return kept, {
        "enabled": True,
        "version": BBOX_FILTER_VERSION,
        "same_label_iou_threshold": float(same_label_iou_threshold),
        "cross_label_iou_threshold": float(cross_label_iou_threshold),
        "mask_evidence_enabled": mask_evidence_enabled,
        "mask_iou_threshold": float(mask_iou_threshold),
        "mask_min_common_frames": int(mask_min_common_frames),
        "mask_max_sampled_frames": int(mask_max_sampled_frames),
        "mask_min_3d_iou": float(mask_min_3d_iou),
        "input_object_count": len(objects),
        "kept_object_count": len(kept),
        "suppressed_object_count": len(suppressions),
        "suppressions": suppressions,
    }


def _track_mask_overlap(
    *,
    left_track: dict[str, Any],
    right_track: dict[str, Any],
    mask_base_dir: Path,
    max_sampled_frames: int,
    np: Any,
    cv2: Any,
) -> dict[str, Any]:
    if max_sampled_frames < 1:
        raise ValueError("max_sampled_frames must be greater than or equal to 1.")

    left_frames = {
        int(frame["frame_index"]): frame for frame in left_track.get("frames", [])
    }
    right_frames = {
        int(frame["frame_index"]): frame for frame in right_track.get("frames", [])
    }
    common_frames = sorted(left_frames.keys() & right_frames.keys())
    if len(common_frames) > max_sampled_frames and max_sampled_frames == 1:
        common_frames = [common_frames[len(common_frames) // 2]]
    elif len(common_frames) > max_sampled_frames:
        common_frames = [
            common_frames[
                round(index * (len(common_frames) - 1) / (max_sampled_frames - 1))
            ]
            for index in range(max_sampled_frames)
        ]
    ious: list[float] = []
    for frame_index in common_frames:
        left_path = Path(left_frames[frame_index]["mask_path"])
        right_path = Path(right_frames[frame_index]["mask_path"])
        if not left_path.is_absolute():
            left_path = mask_base_dir / left_path
        if not right_path.is_absolute():
            right_path = mask_base_dir / right_path
        left_mask = cv2.imread(str(left_path), cv2.IMREAD_GRAYSCALE)
        right_mask = cv2.imread(str(right_path), cv2.IMREAD_GRAYSCALE)
        if left_mask is None or right_mask is None:
            continue
        if right_mask.shape != left_mask.shape:
            right_mask = cv2.resize(
                right_mask,
                (left_mask.shape[1], left_mask.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        left_binary = left_mask > 0
        right_binary = right_mask > 0
        union = int(np.logical_or(left_binary, right_binary).sum())
        if union <= 0:
            continue
        intersection = int(np.logical_and(left_binary, right_binary).sum())
        ious.append(float(intersection / union))
    return {
        "num_common_frames": len(left_frames.keys() & right_frames.keys()),
        "num_evaluated_frames": len(ious),
        "max_iou": float(max(ious)) if ious else 0.0,
        "median_iou": float(np.median(np.asarray(ious))) if ious else 0.0,
    }


def _normalize_label_key(value: Any) -> str:
    return " ".join(str(value).strip().casefold().replace("_", " ").split()).strip(
        ".,;:"
    )


def _bbox_filter_priority(obj: dict[str, Any]) -> tuple[float, int, float, int, int]:
    score = obj.get("mean_score")
    return (
        float(obj.get("tagger_confidence", -1.0)),
        int(obj.get("num_frames_used", 0)),
        float(score) if score is not None else -1.0,
        int(obj.get("num_points_used", 0)),
        -int(obj["track_id"]),
    )


def _aabb_iou(left: dict[str, Any], right: dict[str, Any], np: Any) -> float:
    left_box = left["bbox_3d"]["aabb"]
    right_box = right["bbox_3d"]["aabb"]
    left_min = np.asarray(left_box["min"], dtype=float)
    left_max = np.asarray(left_box["max"], dtype=float)
    right_min = np.asarray(right_box["min"], dtype=float)
    right_max = np.asarray(right_box["max"], dtype=float)
    left_size = np.maximum(left_max - left_min, 0.0)
    right_size = np.maximum(right_max - right_min, 0.0)
    intersection_size = np.maximum(
        np.minimum(left_max, right_max) - np.maximum(left_min, right_min),
        0.0,
    )
    intersection = float(np.prod(intersection_size))
    union = float(np.prod(left_size) + np.prod(right_size) - intersection)
    if not np.isfinite(union) or union <= 0.0:
        return 0.0
    return float(intersection / union)


def merge_object_center_observations(
    center_observations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge frame-level center observations into per-track centers using median.

    Args:
        center_observations (list[dict[str, Any]]): Observations containing
            ``track_id``, optional ``label``, ``center_3d``, and optional
            ``num_points`` fields.

    Returns:
        list[dict[str, Any]]: One object record per track. The final center is
        the coordinate-wise median across frame observations.

    Raises:
        ImportError: Raised when ``numpy`` is unavailable.
        ValueError: Raised when an observation is missing required fields.

    Notes:
        This helper is used for future extension points and also follows the
        "median only" rule. It does not use arithmetic means.
    """

    np, _ = _load_dependencies()
    grouped: dict[int, list[dict[str, Any]]] = {}
    for observation in center_observations:
        if "track_id" not in observation or "center_3d" not in observation:
            raise ValueError("Each center observation must contain track_id and center_3d.")
        grouped.setdefault(int(observation["track_id"]), []).append(observation)

    merged: list[dict[str, Any]] = []
    for track_id in sorted(grouped):
        observations = grouped[track_id]
        centers = np.asarray([item["center_3d"] for item in observations], dtype=float)
        center = np.median(centers, axis=0)
        merged.append(
            {
                "track_id": track_id,
                "label": observations[0].get("label", ""),
                "center_3d": _to_float_list(center),
                "num_frames": len(observations),
                "num_points": int(
                    sum(int(item.get("num_points", 0)) for item in observations)
                ),
            }
        )
    return merged


def _estimate_single_track_center(
    track: dict[str, Any],
    point_map: Any,
    point_conf: Any,
    frame_index_to_array_index: dict[int, int],
    mask_base_dir: Path,
    min_mask_area: int,
    min_point_conf: float,
    outlier_mad_scale: float,
    np: Any,
    cv2: Any,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Estimate one object's center from all valid frame observations."""

    frame_centers: list[Any] = []
    point_conf_values: list[Any] = []
    track_points: list[Any] = []
    scores: list[float] = []
    debug_frames: list[dict[str, Any]] = []
    total_points = 0

    for frame in track.get("frames", []):
        frame_index = int(frame["frame_index"])
        array_index = frame_index_to_array_index[frame_index]
        mask_path = _resolve_mask_path(mask_base_dir=mask_base_dir, mask_path=frame["mask_path"])
        mask = _read_mask(mask_path=mask_path, expected_shape=point_conf.shape[1:], cv2=cv2)
        mask_area = int(mask.sum())
        debug_record: dict[str, Any] = {
            "frame_index": frame_index,
            "mask_area": mask_area,
            "num_valid_points": 0,
            "frame_center_3d": None,
            "skipped_reason": None,
        }

        if "score" in frame and frame["score"] is not None:
            scores.append(float(frame["score"]))

        if mask_area < min_mask_area:
            debug_record["skipped_reason"] = "mask_area_below_min"
            debug_frames.append(debug_record)
            continue

        points = point_map[array_index][mask]
        conf = point_conf[array_index][mask]
        valid = (conf >= min_point_conf) & np.isfinite(conf) & np.isfinite(points).all(axis=1)
        points = points[valid]
        conf = conf[valid]
        if points.size == 0:
            debug_record["skipped_reason"] = "no_valid_points"
            debug_frames.append(debug_record)
            continue

        points, conf = _remove_extreme_outliers(
            points=points,
            conf=conf,
            outlier_mad_scale=outlier_mad_scale,
            np=np,
        )
        if points.size == 0:
            debug_record["skipped_reason"] = "all_points_removed_as_outliers"
            debug_frames.append(debug_record)
            continue

        frame_center = np.median(points, axis=0)
        frame_centers.append(frame_center)
        point_conf_values.append(conf)
        track_points.append(points)
        total_points += int(points.shape[0])
        debug_record["num_valid_points"] = int(points.shape[0])
        debug_record["frame_center_3d"] = _to_float_list(frame_center)
        debug_frames.append(debug_record)

    debug_track = {
        "track_id": int(track["track_id"]),
        "label": str(track.get("label", "")),
        "frames": debug_frames,
    }

    if not frame_centers:
        return None, debug_track

    center_3d = np.median(np.asarray(frame_centers), axis=0)
    all_points = np.concatenate(track_points, axis=0) if track_points else np.asarray([])
    all_point_conf = np.concatenate(point_conf_values) if point_conf_values else np.asarray([])
    object_record = {
        "track_id": int(track["track_id"]),
        "label": str(track.get("label", "")),
        "center_3d": _to_float_list(center_3d),
        "bbox_3d": {
            "aabb": _compute_axis_aligned_bbox(points=all_points, np=np),
        },
        "num_frames_used": len(frame_centers),
        "num_points_used": total_points,
        "mean_score": _safe_mean(scores),
        "median_point_conf": float(np.median(all_point_conf)) if all_point_conf.size else None,
    }
    if isinstance(track.get("merged_from_track_ids"), list):
        object_record["merged_from_track_ids"] = [
            int(track_id) for track_id in track["merged_from_track_ids"]
        ]
    return object_record, debug_track


def _compute_axis_aligned_bbox(points: Any, np: Any) -> dict[str, Any]:
    """Compute a robust axis-aligned 3D bbox from filtered object points."""

    if points.size == 0:
        raise ValueError("Cannot compute bbox_3d from an empty point set.")

    source_num_points = int(points.shape[0])
    bbox_points = points
    if source_num_points >= BBOX_MIN_POINTS_FOR_ROBUST_FILTER:
        median_center = np.median(points, axis=0)
        distances = np.linalg.norm(points - median_center, axis=1)
        distance_threshold = np.percentile(distances, BBOX_RADIAL_KEEP_PERCENTILE)
        radial_keep = distances <= distance_threshold
        if np.any(radial_keep):
            bbox_points = points[radial_keep]
        minimum = np.percentile(bbox_points, BBOX_LOWER_COORDINATE_PERCENTILE, axis=0)
        maximum = np.percentile(bbox_points, BBOX_UPPER_COORDINATE_PERCENTILE, axis=0)
    else:
        minimum = np.min(bbox_points, axis=0)
        maximum = np.max(bbox_points, axis=0)

    center = (minimum + maximum) / 2.0
    size = maximum - minimum
    return {
        "type": "robust_axis_aligned",
        "min": _to_float_list(minimum),
        "max": _to_float_list(maximum),
        "center": _to_float_list(center),
        "size": _to_float_list(size),
        "num_points_used": int(bbox_points.shape[0]),
        "source_num_points": source_num_points,
        "radial_keep_percentile": BBOX_RADIAL_KEEP_PERCENTILE,
        "coordinate_percentile": [
            BBOX_LOWER_COORDINATE_PERCENTILE,
            BBOX_UPPER_COORDINATE_PERCENTILE,
        ],
        "min_points_for_robust_filter": BBOX_MIN_POINTS_FOR_ROBUST_FILTER,
    }


def _remove_extreme_outliers(
    points: Any,
    conf: Any,
    outlier_mad_scale: float,
    np: Any,
) -> tuple[Any, Any]:
    """Remove extreme outlier points using median absolute deviation."""

    if points.shape[0] < 3:
        return points, conf

    center = np.median(points, axis=0)
    absolute_deviation = np.abs(points - center)
    mad = np.median(absolute_deviation, axis=0)
    active_axes = mad > 0

    if not np.any(active_axes):
        return points, conf

    keep = np.ones(points.shape[0], dtype=bool)
    keep &= np.all(
        absolute_deviation[:, active_axes] <= (outlier_mad_scale * mad[active_axes]),
        axis=1,
    )
    filtered = points[keep]
    if filtered.size == 0:
        return points, conf
    return filtered, conf[keep]


def _load_tracks(tracks_json_path: Path) -> list[dict[str, Any]]:
    """Load and validate tracks from ``tracks.json``."""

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


def _build_frame_index_map(
    tracks: list[dict[str, Any]],
    num_point_frames: int,
) -> dict[int, int]:
    """Map track frame indices to VGGT point-map frame indices."""

    frame_indices = sorted(
        {
            int(frame["frame_index"])
            for track in tracks
            for frame in track.get("frames", [])
        }
    )
    if not frame_indices:
        return {}

    max_frame_index = frame_indices[-1]
    if max_frame_index < num_point_frames:
        return {frame_index: frame_index for frame_index in frame_indices}

    if len(frame_indices) == num_point_frames:
        return {
            frame_index: array_index
            for array_index, frame_index in enumerate(frame_indices)
        }

    raise ValueError(
        "Cannot map tracks.json frame_index values to point_map frames. "
        f"Found frame indices {frame_indices[:5]}... with {num_point_frames} "
        "point-map frames."
    )


def _read_mask(mask_path: Path, expected_shape: tuple[int, int], cv2: Any) -> Any:
    """Read a binary mask image and resize it to point-map resolution if needed."""

    if not mask_path.exists():
        raise FileNotFoundError(f"Mask image does not exist: {mask_path}")
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Failed to read mask image: {mask_path}")
    if tuple(mask.shape) != tuple(expected_shape):
        height, width = expected_shape
        mask = cv2.resize(
            mask,
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )
    return mask > 0


def _resolve_mask_path(mask_base_dir: Path, mask_path: str | Path) -> Path:
    """Resolve a mask path from ``tracks.json``."""

    path = Path(mask_path)
    if path.is_absolute():
        return path
    return mask_base_dir / path


def _validate_point_shapes(point_map: Any, point_conf: Any) -> None:
    """Validate VGGT point output shapes."""

    if len(point_map.shape) != 4 or point_map.shape[-1] != 3:
        raise ValueError(f"point_map must have shape [N,H,W,3], got {point_map.shape}")
    if len(point_conf.shape) != 3:
        raise ValueError(f"point_conf must have shape [N,H,W], got {point_conf.shape}")
    if point_map.shape[:3] != point_conf.shape:
        raise ValueError(
            "point_map and point_conf must share [N,H,W] dimensions, got "
            f"{point_map.shape} and {point_conf.shape}"
        )


def _validate_parameters(
    min_mask_area: int,
    min_point_conf: float,
    outlier_mad_scale: float,
    min_track_frames: int,
    short_track_min_score: float,
    short_track_min_points: int,
) -> None:
    """Validate center-estimation numeric parameters."""

    if min_mask_area < 0:
        raise ValueError("min_mask_area must be greater than or equal to 0.")
    if min_point_conf < 0.0:
        raise ValueError("min_point_conf must be greater than or equal to 0.0.")
    if outlier_mad_scale <= 0:
        raise ValueError("outlier_mad_scale must be greater than 0.")
    if min_track_frames < 1:
        raise ValueError("min_track_frames must be greater than or equal to 1.")
    if not 0.0 <= short_track_min_score <= 1.0:
        raise ValueError("short_track_min_score must be in [0, 1].")
    if short_track_min_points < 0:
        raise ValueError("short_track_min_points must be greater than or equal to 0.")


def _to_float_list(values: Any) -> list[float]:
    """Convert a NumPy-like vector to JSON-safe Python floats."""

    if hasattr(values, "tolist"):
        values = values.tolist()
    return [float(value) for value in values]


def _safe_mean(values: list[float]) -> float | None:
    """Return a JSON-safe arithmetic mean for detection scores only."""

    if not values:
        return None
    return float(sum(values) / len(values))


def _load_dependencies() -> tuple[Any, Any]:
    """Import NumPy and OpenCV with a clear error message."""

    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "Object center estimation requires numpy and opencv-python."
        ) from exc
    return np, cv2


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for object-center estimation."""

    parser = argparse.ArgumentParser(
        description="Estimate 3D object centers from tracks.json and VGGT point maps."
    )
    parser.add_argument(
        "--tracks_json",
        type=Path,
        required=True,
        help="Path to Grounded-SAM-2 tracks.json.",
    )
    parser.add_argument(
        "--point_map",
        type=Path,
        required=True,
        help="Path to VGGT point_map.npy.",
    )
    parser.add_argument(
        "--point_conf",
        type=Path,
        required=True,
        help="Path to VGGT point_conf.npy.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Path to write objects.json.",
    )
    parser.add_argument(
        "--debug_output",
        type=Path,
        default=None,
        help="Optional path to write per-frame debug JSON.",
    )
    parser.add_argument(
        "--mask_base_dir",
        type=Path,
        default=None,
        help="Optional base directory for relative mask paths.",
    )
    parser.add_argument(
        "--min_mask_area",
        type=int,
        default=100,
        help="Minimum mask area at point-map resolution.",
    )
    parser.add_argument(
        "--min_point_conf",
        type=float,
        default=0.0,
        help="Minimum VGGT point confidence.",
    )
    parser.add_argument(
        "--outlier_mad_scale",
        type=float,
        default=10.0,
        help="Median absolute deviation multiplier for outlier removal.",
    )
    return parser.parse_args()


def main() -> None:
    """Run object-center estimation from the command line."""

    args = parse_args()
    run_object_center(
        tracks_json_path=args.tracks_json,
        point_map_path=args.point_map,
        point_conf_path=args.point_conf,
        output_path=args.output,
        debug_output_path=args.debug_output,
        mask_base_dir=args.mask_base_dir,
        min_mask_area=args.min_mask_area,
        min_point_conf=args.min_point_conf,
        outlier_mad_scale=args.outlier_mad_scale,
    )


if __name__ == "__main__":
    main()
