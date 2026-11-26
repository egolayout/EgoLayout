"""Consolidate fragmented SAM tracks with temporal, mask, 3D, and appearance evidence."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


TRACK_CONSOLIDATION_VERSION = 1
DEFAULT_MASK_IOU_THRESHOLD = 0.50
DEFAULT_COVISIBLE_DISJOINT_IOU = 0.05
DEFAULT_MAX_CENTER_DISTANCE = 0.20
DEFAULT_SIZE_FACTOR = 1.25
DEFAULT_MAX_FRAME_GAP = 16
DEFAULT_APPEARANCE_SIMILARITY = 0.80
DEFAULT_MAX_DESCRIPTOR_FRAMES = 5


@dataclass
class _TrackDescriptor:
    track: dict[str, Any]
    center: Any | None
    radius: float
    masks: dict[int, Any]
    appearance: Any | None
    frame_indices: set[int]


def consolidate_tracks_3d(
    *,
    tracks_json_path: str | Path,
    point_map_path: str | Path,
    point_conf_path: str | Path,
    frame_dir: str | Path,
    output_path: str | Path,
    debug_output_path: str | Path,
    mask_base_dir: str | Path | None = None,
    min_point_conf: float = 0.0,
    mask_iou_threshold: float = DEFAULT_MASK_IOU_THRESHOLD,
    covisible_disjoint_iou: float = DEFAULT_COVISIBLE_DISJOINT_IOU,
    max_center_distance: float = DEFAULT_MAX_CENTER_DISTANCE,
    size_factor: float = DEFAULT_SIZE_FACTOR,
    max_frame_gap: int = DEFAULT_MAX_FRAME_GAP,
    appearance_similarity: float = DEFAULT_APPEARANCE_SIMILARITY,
    max_descriptor_frames: int = DEFAULT_MAX_DESCRIPTOR_FRAMES,
) -> dict[str, Any]:
    """Merge likely fragments while preserving co-visible distinct instances."""

    import cv2
    import numpy as np

    tracks_json_path = Path(tracks_json_path)
    point_map_path = Path(point_map_path)
    point_conf_path = Path(point_conf_path)
    frame_dir = Path(frame_dir)
    output_path = Path(output_path)
    debug_output_path = Path(debug_output_path)
    mask_base_dir = Path(mask_base_dir) if mask_base_dir is not None else tracks_json_path.parent
    payload = json.loads(tracks_json_path.read_text(encoding="utf-8"))
    tracks = payload.get("tracks")
    if not isinstance(tracks, list):
        raise ValueError("tracks.json must contain a top-level tracks list.")
    point_map = np.load(point_map_path, mmap_mode="r")
    point_conf = np.load(point_conf_path, mmap_mode="r")
    if point_map.ndim != 4 or point_map.shape[-1] != 3:
        raise ValueError(f"point_map must have shape [N,H,W,3], got {point_map.shape}")
    if point_conf.shape != point_map.shape[:-1]:
        raise ValueError("point_conf shape must match point_map spatial dimensions.")
    frame_paths = sorted(
        (path for path in frame_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"}),
        key=_frame_path_index,
    )
    descriptors = [
        _build_descriptor(
            track=track,
            point_map=point_map,
            point_conf=point_conf,
            frame_paths=frame_paths,
            mask_base_dir=mask_base_dir,
            min_point_conf=min_point_conf,
            max_descriptor_frames=max_descriptor_frames,
            np=np,
            cv2=cv2,
        )
        for track in tracks
    ]

    parent = list(range(len(tracks)))
    cannot_merge: set[tuple[int, int]] = set()
    candidates: list[tuple[float, int, int, dict[str, Any]]] = []
    pair_events: list[dict[str, Any]] = []
    for left_index, left in enumerate(descriptors):
        for right_index in range(left_index + 1, len(descriptors)):
            right = descriptors[right_index]
            if _normalize_label(left.track.get("label")) != _normalize_label(right.track.get("label")):
                continue
            decision, score, evidence = _classify_pair(
                left=left,
                right=right,
                mask_iou_threshold=mask_iou_threshold,
                covisible_disjoint_iou=covisible_disjoint_iou,
                max_center_distance=max_center_distance,
                size_factor=size_factor,
                max_frame_gap=max_frame_gap,
                appearance_similarity=appearance_similarity,
                np=np,
            )
            if decision == "cannot_merge":
                cannot_merge.add((left_index, right_index))
                pair_events.append(_pair_event(left, right, decision, evidence))
            elif decision == "merge":
                candidates.append((score, left_index, right_index, evidence))

    for score, left_index, right_index, evidence in sorted(candidates, reverse=True):
        left_root = _find(parent, left_index)
        right_root = _find(parent, right_index)
        if left_root == right_root:
            continue
        left_members = [index for index in range(len(parent)) if _find(parent, index) == left_root]
        right_members = [index for index in range(len(parent)) if _find(parent, index) == right_root]
        if any(
            (min(left, right), max(left, right)) in cannot_merge
            for left in left_members
            for right in right_members
        ):
            continue
        parent[right_root] = left_root
        pair_events.append(
            _pair_event(
                descriptors[left_index],
                descriptors[right_index],
                "merge",
                {**evidence, "score": float(score)},
            )
        )

    components: dict[int, list[dict[str, Any]]] = {}
    for index, track in enumerate(tracks):
        components.setdefault(_find(parent, index), []).append(track)
    consolidated = [_merge_component(component) for component in components.values()]
    consolidated.sort(key=lambda track: int(track["track_id"]))
    result = {"tracks": consolidated}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    debug = {
        "version": TRACK_CONSOLIDATION_VERSION,
        "parameters": {
            "min_point_conf": min_point_conf,
            "mask_iou_threshold": mask_iou_threshold,
            "covisible_disjoint_iou": covisible_disjoint_iou,
            "max_center_distance": max_center_distance,
            "size_factor": size_factor,
            "max_frame_gap": max_frame_gap,
            "appearance_similarity": appearance_similarity,
            "max_descriptor_frames": max_descriptor_frames,
        },
        "input_track_count": len(tracks),
        "output_track_count": len(consolidated),
        "merged_track_count": len(tracks) - len(consolidated),
        "components": [
            {
                "track_id": int(track["track_id"]),
                "merged_from_track_ids": track.get("merged_from_track_ids", [track["track_id"]]),
            }
            for track in consolidated
        ],
        "pair_events": pair_events,
    }
    debug_output_path.parent.mkdir(parents=True, exist_ok=True)
    debug_output_path.write_text(json.dumps(debug, indent=2), encoding="utf-8")
    return result


def _build_descriptor(
    *,
    track: dict[str, Any],
    point_map: Any,
    point_conf: Any,
    frame_paths: list[Path],
    mask_base_dir: Path,
    min_point_conf: float,
    max_descriptor_frames: int,
    np: Any,
    cv2: Any,
) -> _TrackDescriptor:
    ranked: list[tuple[int, dict[str, Any]]] = []
    for frame in track.get("frames", []):
        mask = cv2.imread(str(mask_base_dir / frame["mask_path"]), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        ranked.append((int((mask > 0).sum()), frame))
    ranked.sort(key=lambda item: (-item[0], int(item[1]["frame_index"])))
    centers: list[Any] = []
    radii: list[float] = []
    masks: dict[int, Any] = {}
    appearances: list[Any] = []
    for _, frame in ranked[:max_descriptor_frames]:
        frame_index = int(frame["frame_index"])
        if frame_index < 0 or frame_index >= point_map.shape[0]:
            continue
        mask = cv2.imread(str(mask_base_dir / frame["mask_path"]), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        binary = mask > 0
        masks[frame_index] = binary
        point_mask = cv2.resize(
            binary.astype("uint8"),
            (point_map.shape[2], point_map.shape[1]),
            interpolation=cv2.INTER_NEAREST,
        ) > 0
        points = point_map[frame_index][point_mask]
        conf = point_conf[frame_index][point_mask]
        valid = (conf >= min_point_conf) & np.isfinite(conf) & np.isfinite(points).all(axis=1)
        points = points[valid]
        if points.size:
            center = np.median(points, axis=0)
            centers.append(center)
            radii.append(float(np.percentile(np.linalg.norm(points - center, axis=1), 75)))
        if frame_index < len(frame_paths):
            appearance = _masked_color_histogram(
                image_path=frame_paths[frame_index],
                mask=binary,
                np=np,
                cv2=cv2,
            )
            if appearance is not None:
                appearances.append(appearance)
    center = np.median(np.asarray(centers), axis=0) if centers else None
    radius = float(np.median(np.asarray(radii))) if radii else 0.0
    appearance = None
    if appearances:
        appearance = np.mean(np.asarray(appearances), axis=0)
        norm = float(np.linalg.norm(appearance))
        if norm > 0:
            appearance = appearance / norm
    return _TrackDescriptor(
        track=track,
        center=center,
        radius=radius,
        masks=masks,
        appearance=appearance,
        frame_indices={int(frame["frame_index"]) for frame in track.get("frames", [])},
    )


def _classify_pair(
    *,
    left: _TrackDescriptor,
    right: _TrackDescriptor,
    mask_iou_threshold: float,
    covisible_disjoint_iou: float,
    max_center_distance: float,
    size_factor: float,
    max_frame_gap: int,
    appearance_similarity: float,
    np: Any,
) -> tuple[str, float, dict[str, Any]]:
    all_common_frames = sorted(left.frame_indices & right.frame_indices)
    common_frames = sorted(set(left.masks) & set(right.masks))
    if common_frames:
        mask_iou = max(_mask_iou(left.masks[index], right.masks[index], np=np) for index in common_frames)
        evidence = {"common_frames": common_frames, "mask_iou": float(mask_iou)}
        if mask_iou >= mask_iou_threshold:
            return "merge", float(mask_iou), evidence
        if mask_iou <= covisible_disjoint_iou:
            return "cannot_merge", 0.0, evidence
        return "indeterminate", 0.0, evidence
    if left.center is None or right.center is None:
        return "indeterminate", 0.0, {}
    if all_common_frames:
        return "indeterminate", 0.0, {"common_frames": all_common_frames}
    if not left.frame_indices or not right.frame_indices:
        return "indeterminate", 0.0, {}
    frame_gap = min(abs(left_frame - right_frame) for left_frame in left.frame_indices for right_frame in right.frame_indices)
    center_distance = float(np.linalg.norm(left.center - right.center))
    distance_threshold = max(
        max_center_distance,
        size_factor * min(left.radius, right.radius),
    )
    similarity = _cosine_similarity(left.appearance, right.appearance, np=np)
    evidence = {
        "frame_gap": int(frame_gap),
        "center_distance": center_distance,
        "distance_threshold": float(distance_threshold),
        "appearance_similarity": similarity,
    }
    if (
        frame_gap <= max_frame_gap
        and center_distance <= distance_threshold
        and similarity is not None
        and similarity >= appearance_similarity
    ):
        distance_score = 1.0 - min(1.0, center_distance / max(distance_threshold, 1e-8))
        return "merge", float(0.5 * distance_score + 0.5 * similarity), evidence
    return "indeterminate", 0.0, evidence


def _merge_component(component: list[dict[str, Any]]) -> dict[str, Any]:
    representative = max(component, key=_track_priority)
    by_frame: dict[int, dict[str, Any]] = {}
    for track in component:
        for frame in track.get("frames", []):
            frame_index = int(frame["frame_index"])
            current = by_frame.get(frame_index)
            if current is None or _frame_score(frame) > _frame_score(current):
                by_frame[frame_index] = dict(frame)
    return {
        "track_id": int(representative["track_id"]),
        "label": str(representative.get("label", "")),
        "merged_from_track_ids": sorted(int(track["track_id"]) for track in component),
        "frames": [by_frame[index] for index in sorted(by_frame)],
    }


def _track_priority(track: dict[str, Any]) -> tuple[int, float, int]:
    scores = [float(frame["score"]) for frame in track.get("frames", []) if frame.get("score") is not None]
    mean_score = sum(scores) / len(scores) if scores else -1.0
    return len(track.get("frames", [])), mean_score, -int(track["track_id"])


def _frame_score(frame: dict[str, Any]) -> float:
    score = frame.get("score")
    return float(score) if score is not None else -1.0


def _masked_color_histogram(image_path: Path, mask: Any, np: Any, cv2: Any) -> Any | None:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    if mask.shape != image.shape[:2]:
        mask = cv2.resize(
            mask.astype("uint8"),
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ) > 0
    pixels = image[mask]
    if pixels.size == 0:
        return None
    histograms = [np.histogram(pixels[:, channel], bins=16, range=(0, 256))[0] for channel in range(3)]
    histogram = np.concatenate(histograms).astype(float)
    norm = float(np.linalg.norm(histogram))
    return histogram / norm if norm > 0 else None


def _cosine_similarity(left: Any | None, right: Any | None, np: Any) -> float | None:
    if left is None or right is None:
        return None
    return float(np.clip(np.dot(left, right), -1.0, 1.0))


def _mask_iou(left: Any, right: Any, np: Any) -> float:
    if left.shape != right.shape:
        return 0.0
    union = int(np.logical_or(left, right).sum())
    if union == 0:
        return 0.0
    return float(np.logical_and(left, right).sum() / union)


def _find(parent: list[int], index: int) -> int:
    while parent[index] != index:
        parent[index] = parent[parent[index]]
        index = parent[index]
    return index


def _pair_event(
    left: _TrackDescriptor,
    right: _TrackDescriptor,
    decision: str,
    evidence: dict[str, Any],
) -> dict[str, Any]:
    return {
        "left_track_id": int(left.track["track_id"]),
        "right_track_id": int(right.track["track_id"]),
        "label": str(left.track.get("label", "")),
        "decision": decision,
        **evidence,
    }


def _normalize_label(value: Any) -> str:
    return " ".join(str(value or "").strip().casefold().split())


def _frame_path_index(path: Path) -> int:
    stem = path.stem
    value = stem.removeprefix("frame_")
    return int(value) if value.isdigit() else 0
