from __future__ import annotations

import hashlib
import json
import math
import random
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .manifest import load_manifest
from egolayout.evaluation.progress import SceneProgress


POSITION_NEAR_THRESHOLD = 0.20
POSITION_FAR_THRESHOLD = 0.65
SCANNET_SIZE_THRESHOLDS_M = (0.35, 1.20)
MIN_HEADING_CONFIDENCE = 0.50
MIN_HEADING_HORIZONTAL_ASPECT = 1.25
MIN_PROJECTED_SIDE_PX = 16.0
MIN_PROJECTED_AREA_PX = 256.0
SCANNET_OCCLUSION_RENDER_MAX_DIM = 320
SCANNET_MIN_VISIBLE_FRACTION = 0.10
SCANNET_DEPTH_TOLERANCE_M = 0.08
SCANNET_ATTACHED_BOX_GAP_M = 0.05
EGO4D_DEPTH_TOLERANCE_SCALE = 0.05
EGO4D_ATTACHED_BOX_GAP_SCALE = 0.05
TARGET_SAMPLE_SEED = 20260723
TARGET_SAMPLE_MIN = 3
TARGET_SAMPLE_MAX = 8
GROUND_TRUTH_VERSION = 6
UNSCORABLE_PLACEHOLDER_LABELS = {
    "object",
    "other",
    "unknown",
    "unknown_object",
    "unlabeled",
    "misc",
    "miscellaneous",
}


def prepare_ground_truth(
    manifest_path: Path | str,
    output_dir: Path | str,
    overwrite: bool = False,
) -> dict[str, Any]:
    manifest = load_manifest(manifest_path)
    output_dir = Path(output_dir)
    counts = {"written": 0, "reused": 0, "failed": 0}
    failures: list[dict[str, str]] = []
    progress = SceneProgress("prepare", len(manifest["scenes"]), details=counts)
    for scene in manifest["scenes"]:
        target = output_dir / scene["source"] / f"{scene['scene_id']}.json"
        if target.is_file() and not overwrite:
            try:
                existing = json.loads(target.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                existing = None
            if isinstance(existing, dict) and existing.get("version") == GROUND_TRUTH_VERSION:
                counts["reused"] += 1
                progress.update(scene_id=scene["scene_id"], status="reused", details=counts)
                continue
        try:
            payload = compile_scene_ground_truth(scene)
            target.parent.mkdir(parents=True, exist_ok=True)
            _atomic_json(target, payload)
            counts["written"] += 1
            status = "written"
        except Exception as exc:  # Keep one bad scene from blocking a large corpus.
            counts["failed"] += 1
            failures.append({"scene_id": scene["scene_id"], "error": str(exc)})
            status = "failed"
        progress.update(scene_id=scene["scene_id"], status=status, details=counts)
    progress.finish(details=counts)
    summary = {"counts": counts, "failures": failures}
    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_json(output_dir / "prepare_summary.json", summary)
    return summary


def compile_scene_ground_truth(scene: dict[str, Any]) -> dict[str, Any]:
    source = scene["source"]
    scene_dir = Path(scene["scene_dir"])
    gt_source_path = Path(scene["ground_truth_source_path"])
    _verify_sha256(gt_source_path, scene.get("ground_truth_source_sha256"))
    selection_path = Path(scene["selection_path"])
    _verify_sha256(selection_path, scene.get("selection_sha256"))
    raw = json.loads(gt_source_path.read_text(encoding="utf-8"))
    objects = raw.get("objects", raw) if isinstance(raw, dict) else raw
    if not isinstance(objects, list):
        raise ValueError("Ground truth source does not contain an objects array")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    image_sizes = [_image_size(Path(item["path"])) for item in scene["images"]]

    if source == "scannetpp":
        compatibility_error = _scannet_anchor_compatibility_error(selection)
        if compatibility_error is not None:
            return _unavailable_payload(
                scene=scene,
                source=source,
                image_sizes=image_sizes,
                reason=compatibility_error,
                visibility_quality="not_evaluable",
                coordinate_meta={
                    "transform": "not applied",
                    "required_input": "ScanNet++ iPhone frame 0 anchored selection version 2",
                },
            )
        converted, coordinate_meta = _convert_scannet(scene_dir, objects, selection, image_sizes)
        size_policy = "metric_thresholds"
        visibility_quality = "iphone_3d_bbox_proxy_zbuffer_object_occlusion"
    elif source == "ego4d":
        converted, coordinate_meta = _convert_ego4d(objects, selection, image_sizes)
        size_policy = "scene_relative_tertiles"
        visibility_quality = "3d_bbox_proxy_zbuffer_assumed_90deg_fov"
    else:
        raise ValueError(f"Unsupported scene source: {source}")

    visible_before_label_filter = [item for item in converted if item["observed_in"]]
    visible = [item for item in visible_before_label_filter if is_scorable_label(item["label"])]
    ignored_placeholder_count = len(visible_before_label_filter) - len(visible)
    if not visible:
        return _unavailable_payload(
            scene=scene,
            source=source,
            image_sizes=image_sizes,
            reason="no annotated object center passed the selected-view visibility test",
            visibility_quality=visibility_quality,
            coordinate_meta=coordinate_meta,
        )

    origin_candidates = [
        item for item in visible if len(item["observed_in"]) == len(image_sizes)
    ]
    if not origin_candidates:
        origin_candidates = [item for item in visible if len(item["observed_in"]) >= 2]
    if not origin_candidates:
        origin_candidates = visible
    origin = np.median(
        np.stack([item["anchor_center"] for item in origin_candidates]), axis=0
    )
    centered = np.stack([item["anchor_center"] - origin for item in visible])
    position_scale = _position_scales(centered, visible)
    size_thresholds = _size_thresholds(visible, source)

    target_objects: list[dict[str, Any]] = []
    instances: list[dict[str, Any]] = []
    visible.sort(key=lambda item: (str(item["label"]), str(item["source_id"])))
    for index, item in enumerate(visible, 1):
        center = item["anchor_center"] - origin
        position_code = {
            axis: _position_code(float(center[i]), float(position_scale[i]))
            for i, axis in enumerate(("x", "y", "z"))
        }
        size_code = {
            axis: _size_code(float(item["anchor_size"][i]), size_thresholds[i])
            for i, axis in enumerate(("w", "h", "d"))
        }
        heading_code, heading_evaluable = _heading_code(item)
        target = {
            "id": f"o{index}",
            "label": normalize_label(item["label"]),
            "observed_in": item["observed_in"],
            "position_code": position_code,
            "size_code": size_code,
            "heading_code": heading_code,
        }
        target_objects.append(target)
        instances.append(
            {
                "id": target["id"],
                "source_object_id": item["source_id"],
                "label_raw": item["label"],
                "center_continuous": center.tolist(),
                "size_continuous": item["anchor_size"].tolist(),
                "heading_continuous": (
                    item["anchor_heading"].tolist()
                    if item.get("anchor_heading") is not None
                    else None
                ),
                "heading_evaluable": heading_evaluable,
                "visibility_method": item["visibility_method"],
            }
        )

    sampled_objects, sampled_instances, sampling = _sample_evaluation_targets(
        scene["scene_id"], target_objects, instances
    )
    sampling_available = bool(sampled_objects)

    return {
        "version": GROUND_TRUTH_VERSION,
        "scene_id": scene["scene_id"],
        "source": source,
        "num_views": len(image_sizes),
        "images": [item["name"] for item in scene["images"]],
        "evaluation_status": "evaluable" if sampling_available else "gt_unavailable",
        **(
            {}
            if sampling_available
            else {
                "evaluation_status_reason": (
                    "no visible scorable object label is available for target sampling"
                )
            }
        ),
        "quality": {
            "object_identity": (
                "official_3d_instances" if source == "scannetpp" else "pipeline_pseudo_ground_truth"
            ),
            "visibility": visibility_quality,
            "heading": "orient_anything_pseudo_ground_truth_with_geometric_gate",
            "metric_scale": source == "scannetpp",
            "capability_metrics_evaluable": sampling_available,
            "ignored_placeholder_instances": ignored_placeholder_count,
            "metric_roles": (
                {
                    "cross_view_identity": "bbox_proxy_object_occlusion_diagnostic",
                    "position": "primary_for_queried_official_instances",
                    "size": "primary_for_queried_official_instances",
                    "heading": "diagnostic_pseudo_ground_truth",
                }
                if source == "scannetpp"
                else {
                    "cross_view_identity": "bbox_proxy_object_occlusion_diagnostic",
                    "position": "queried_pipeline_pseudo_ground_truth",
                    "size": "scene_relative_diagnostic",
                    "heading": "diagnostic_pseudo_ground_truth",
                }
            ),
        },
        "coordinate_frame": {
            **coordinate_meta,
            "origin_policy": "median center of objects visible in all views; fallback >=2; fallback union",
            "origin_before_centering": origin.tolist(),
            "axes": {"x": "View 1 right", "y": "opposite gravity", "z": "View 1 horizontal forward"},
        },
        "coding_policy": {
            "position": {
                "scale": position_scale.tolist(),
                "normalized_thresholds": [POSITION_NEAR_THRESHOLD, POSITION_FAR_THRESHOLD],
            },
            "size": {
                "policy": size_policy,
                "thresholds_per_axis": {
                    axis: list(size_thresholds[i]) for i, axis in enumerate(("w", "h", "d"))
                },
            },
            "heading": {
                "confidence_min": MIN_HEADING_CONFIDENCE,
                "horizontal_bbox_aspect_min": MIN_HEADING_HORIZONTAL_ASPECT,
                "quantization": "nearest of 8 horizontal directions",
            },
        },
        "evaluation_query": sampling,
        "target": {"objects": sampled_objects},
        "instances": sampled_instances,
        "all_target": {"objects": target_objects},
        "all_instances": instances,
    }


def _sample_evaluation_targets(
    scene_id: str,
    objects: list[dict[str, Any]],
    instances: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    label_groups: dict[str, list[int]] = {}
    for index, item in enumerate(objects):
        label_groups.setdefault(normalize_label(item["label"]), []).append(index)
    desired_count = min(
        len(objects),
        TARGET_SAMPLE_MAX,
        max(TARGET_SAMPLE_MIN, math.ceil(math.sqrt(len(objects)))) if objects else 0,
    )
    sample_count = min(desired_count, len(label_groups))
    seed_material = f"{TARGET_SAMPLE_SEED}:{scene_id}".encode("utf-8")
    scene_seed = int.from_bytes(hashlib.sha256(seed_material).digest()[:8], "big")
    rng = random.Random(scene_seed)
    remaining_labels = sorted(label_groups)
    selected: list[tuple[str, int]] = []

    def select_one(predicate: Any) -> None:
        if len(selected) >= sample_count:
            return
        labels = [
            label
            for label in remaining_labels
            if any(predicate(objects[index]) for index in label_groups[label])
        ]
        if not labels:
            return
        label = _weighted_label_choice(rng, labels, label_groups)
        matching_instances = [
            index for index in label_groups[label] if predicate(objects[index])
        ]
        selected.append((label, rng.choice(matching_instances)))
        remaining_labels.remove(label)

    # Cover the three metric-specific strata before random filling. The selected
    # values themselves are never exposed; only the IDs and labels enter the prompt.
    select_one(lambda item: isinstance(item.get("heading_code"), dict))
    select_one(lambda item: len(item.get("observed_in", [])) > 1)
    select_one(lambda item: len(item.get("observed_in", [])) == 1)
    while len(selected) < sample_count and remaining_labels:
        label = _weighted_label_choice(rng, remaining_labels, label_groups)
        selected.append((label, rng.choice(label_groups[label])))
        remaining_labels.remove(label)

    sampled_objects: list[dict[str, Any]] = []
    sampled_instances: list[dict[str, Any]] = []
    query_objects: list[dict[str, Any]] = []
    for query_index, (label, source_index) in enumerate(selected, 1):
        query_id = f"o{query_index}"
        target = dict(objects[source_index])
        target["id"] = query_id
        instance = dict(instances[source_index])
        instance["id"] = query_id
        instance["all_target_id"] = objects[source_index]["id"]
        sampled_objects.append(target)
        sampled_instances.append(instance)
        reference_is_cross_view = len(target.get("observed_in", [])) > 1
        reference_has_heading = isinstance(target.get("heading_code"), dict)
        approximate_candidates = [
            objects[index]["id"]
            for index in label_groups[label]
            if (len(objects[index].get("observed_in", [])) > 1)
            == reference_is_cross_view
            and isinstance(objects[index].get("heading_code"), dict)
            == reference_has_heading
        ]
        query_objects.append(
            {
                "id": query_id,
                "label": target["label"],
                "label_frequency": len(label_groups[label]),
                "sampling_weight": _label_sampling_weight(len(label_groups[label])),
                "reference_all_target_id": objects[source_index]["id"],
                "candidate_all_target_ids": approximate_candidates,
            }
        )

    return sampled_objects, sampled_instances, {
        "version": 2,
        "strategy": "deterministic_stratified_inverse_label_frequency",
        "seed": TARGET_SAMPLE_SEED,
        "scene_seed": scene_seed,
        "full_object_count": len(objects),
        "distinct_label_count": len(label_groups),
        "desired_count": desired_count,
        "selected_count": len(sampled_objects),
        "objects": query_objects,
    }


def _label_sampling_weight(frequency: int) -> float:
    return 1.0 / max(int(frequency), 1)


def _weighted_label_choice(
    rng: random.Random,
    labels: list[str],
    label_groups: dict[str, list[int]],
) -> str:
    weights = [_label_sampling_weight(len(label_groups[label])) for label in labels]
    return rng.choices(labels, weights=weights, k=1)[0]


def normalize_label(label: Any) -> str:
    value = re.sub(r"[^a-z0-9]+", "_", str(label).strip().lower()).strip("_")
    if not value:
        return "unknown_object"
    tokens = value.split("_")
    final = tokens[-1]
    if len(final) > 4 and final.endswith("ies"):
        final = final[:-3] + "y"
    elif len(final) > 4 and final.endswith(("ches", "shes", "xes", "zes")):
        final = final[:-2]
    elif len(final) > 3 and final.endswith("s") and not final.endswith(("ss", "us", "is")):
        final = final[:-1]
    tokens[-1] = final
    return "_".join(tokens)


def is_scorable_label(label: Any) -> bool:
    return normalize_label(label) not in UNSCORABLE_PLACEHOLDER_LABELS


def _scannet_anchor_compatibility_error(selection: Any) -> str | None:
    if not isinstance(selection, dict):
        return "ScanNet++ selection.json is not an object"
    if selection.get("source") != "ScanNet++ iPhone RGB":
        return "legacy ScanNet++ DSLR views do not share the pipeline View-1 anchor"
    if selection.get("camera_convention") != "opencv_c2w_x_right_y_down_z_forward":
        return "ScanNet++ iPhone camera convention is missing or unsupported"
    anchor = selection.get("coordinate_anchor")
    images = selection.get("selected_images")
    if not isinstance(anchor, dict) or anchor.get("frame_index") != 0:
        return "ScanNet++ multiview selection is not anchored at iPhone frame 0"
    if not isinstance(images, list) or len(images) not in {2, 3}:
        return "ScanNet++ multiview selection must contain 2 or 3 iPhone views"
    first = images[0] if images else None
    if not isinstance(first, dict) or first.get("frame_index") != 0:
        return "ScanNet++ View 1 is not iPhone frame 0"
    return None


def _unavailable_payload(
    *,
    scene: dict[str, Any],
    source: str,
    image_sizes: list[tuple[int, int]],
    reason: str,
    visibility_quality: str,
    coordinate_meta: dict[str, Any],
) -> dict[str, Any]:
    return {
        "version": GROUND_TRUTH_VERSION,
        "scene_id": scene["scene_id"],
        "source": source,
        "num_views": len(image_sizes),
        "images": [item["name"] for item in scene["images"]],
        "evaluation_status": "gt_unavailable",
        "evaluation_status_reason": reason,
        "quality": {
            "object_identity": (
                "official_3d_instances" if source == "scannetpp" else "pipeline_pseudo_ground_truth"
            ),
            "visibility": visibility_quality,
            "heading": "not_evaluable",
            "metric_scale": source == "scannetpp",
            "capability_metrics_evaluable": False,
        },
        "coordinate_frame": coordinate_meta,
        "coding_policy": None,
        "evaluation_query": {
            "version": 1,
            "strategy": "unavailable",
            "objects": [],
            "selected_count": 0,
        },
        "target": {"objects": []},
        "instances": [],
        "all_target": {"objects": []},
        "all_instances": [],
    }


def _convert_scannet(
    scene_dir: Path,
    objects: list[dict[str, Any]],
    selection: dict[str, Any],
    image_sizes: list[tuple[int, int]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    metadata_path = scene_dir / "scannetpp_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    source_to_canonical = np.asarray(
        metadata["coordinate_alignment"]["source_to_canonical"], dtype=np.float64
    )
    canonical_to_source = np.linalg.inv(source_to_canonical)
    views = selection.get("selected_images", [])[: len(image_sizes)]
    if len(views) != len(image_sizes):
        raise ValueError("ScanNet++ selection and manifest image counts differ")
    first_pose = np.asarray(views[0]["transform_matrix"], dtype=np.float64)
    source_up = np.array([0.0, 0.0, 1.0])
    source_down = -source_up
    camera_forward = first_pose[:3, 2].copy()
    forward = camera_forward - np.dot(camera_forward, source_up) * source_up
    forward = _unit(forward)
    right = _unit(np.cross(source_down, forward))
    forward = _unit(np.cross(right, source_down))
    basis = np.stack([right, source_up, forward], axis=0)
    prepared: list[dict[str, Any]] = []
    for index, obj in enumerate(objects):
        corners_canonical = _object_corners(obj)
        if corners_canonical is None:
            continue
        corners_source = _transform_points(canonical_to_source, corners_canonical)
        center_source = _transform_points(
            canonical_to_source, np.asarray([obj["center_3d"]], dtype=np.float64)
        )[0]
        anchor_corners = corners_source @ basis.T
        anchor_center = center_source @ basis.T
        heading = _object_heading(obj)
        anchor_heading = None
        if heading is not None:
            source_heading = canonical_to_source[:3, :3] @ heading
            anchor_heading = _unit(basis @ source_heading)
        prepared.append(
            {
                "obj": obj,
                "index": index,
                "center_source": center_source,
                "corners_source": corners_source,
                "anchor_center": anchor_center,
                "anchor_size": np.ptp(anchor_corners, axis=0),
                "anchor_heading": anchor_heading,
            }
        )

    observed_by_object = _visible_scannet_bbox_zbuffer(
        [item["center_source"] for item in prepared],
        [item["corners_source"] for item in prepared],
        views,
        image_sizes,
    )
    converted: list[dict[str, Any]] = []
    for item, observed in zip(prepared, observed_by_object):
        converted.append(
            _converted_object(
                item["obj"],
                item["index"],
                item["anchor_center"],
                item["anchor_size"],
                observed,
                item["anchor_heading"],
                "bbox_proxy_zbuffer_center_depth",
            )
        )
    return converted, {
        "transform": "ScanNet++ aligned mesh -> gravity-aligned iPhone View 1",
        "camera_pose_source": "multiview_images/selection.json aligned OpenCV c2w",
        "source_pose_assumption": None,
        "anchor_frame_index": 0,
        "basis_rows_source": basis.tolist(),
        "visibility": {
            "method": "projected_3d_bbox_proxy_zbuffer",
            "render_max_dimension": SCANNET_OCCLUSION_RENDER_MAX_DIM,
            "minimum_visible_fraction": SCANNET_MIN_VISIBLE_FRACTION,
            "depth_tolerance_m": SCANNET_DEPTH_TOLERANCE_M,
            "attached_box_gap_m": SCANNET_ATTACHED_BOX_GAP_M,
            "limitation": "object-object occlusion only; structural occluders are unavailable",
        },
    }


def _convert_ego4d(
    objects: list[dict[str, Any]],
    selection: list[dict[str, Any]],
    image_sizes: list[tuple[int, int]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    views = sorted(selection, key=lambda item: item.get("order", 0))[: len(image_sizes)]
    if len(views) != len(image_sizes):
        raise ValueError("Ego4D selection and manifest image counts differ")
    basis = np.diag([1.0, -1.0, 1.0])
    prepared: list[dict[str, Any]] = []
    for index, obj in enumerate(objects):
        corners = _object_corners(obj)
        if corners is None:
            continue
        center = np.asarray(obj["center_3d"], dtype=np.float64)
        anchor_corners = corners @ basis.T
        anchor_center = basis @ center
        heading = _object_heading(obj)
        anchor_heading = _unit(basis @ heading) if heading is not None else None
        prepared.append(
            {
                "obj": obj,
                "index": index,
                "center": center,
                "corners": corners,
                "anchor_center": anchor_center,
                "anchor_size": np.ptp(anchor_corners, axis=0),
                "anchor_heading": anchor_heading,
            }
        )

    scene_scale = _bbox_scene_scale([item["corners"] for item in prepared])
    depth_tolerance = max(scene_scale * EGO4D_DEPTH_TOLERANCE_SCALE, 1e-6)
    attached_box_gap = max(scene_scale * EGO4D_ATTACHED_BOX_GAP_SCALE, 1e-6)
    observed_by_object = _visible_ego4d_bbox_zbuffer(
        [item["center"] for item in prepared],
        [item["corners"] for item in prepared],
        views,
        image_sizes,
        depth_tolerance=depth_tolerance,
        attached_box_gap=attached_box_gap,
    )
    converted: list[dict[str, Any]] = []
    for item, observed in zip(prepared, observed_by_object):
        converted.append(
            _converted_object(
                item["obj"],
                item["index"],
                item["anchor_center"],
                item["anchor_size"],
                observed,
                item["anchor_heading"],
                "bbox_proxy_zbuffer_center_depth_assumed_90deg_fov",
            )
        )
    return converted, {
        "transform": "G3T-Long gravity frame (+Y down) -> prompt frame (+Y up)",
        "camera_pose_source": "multiview_images/selection.json",
        "basis_rows_source": basis.tolist(),
        "visibility": {
            "method": "projected_3d_bbox_proxy_zbuffer",
            "horizontal_fov_assumption_deg": 90.0,
            "render_max_dimension": SCANNET_OCCLUSION_RENDER_MAX_DIM,
            "minimum_visible_fraction": SCANNET_MIN_VISIBLE_FRACTION,
            "scene_scale_bbox_median_diagonal": scene_scale,
            "depth_tolerance_scene_units": depth_tolerance,
            "attached_box_gap_scene_units": attached_box_gap,
            "limitation": "pseudo-geometry object-object occlusion only",
        },
    }


def _converted_object(
    obj: dict[str, Any],
    index: int,
    center: np.ndarray,
    size: np.ndarray,
    observed: list[int],
    heading: np.ndarray | None,
    visibility_method: str,
) -> dict[str, Any]:
    source_id = obj.get("track_id", obj.get("object_id", obj.get("annotation_id", index + 1)))
    orientation = obj.get("orientation_3d") or {}
    return {
        "source_id": source_id,
        "label": obj.get("label", "unknown_object"),
        "anchor_center": center,
        "anchor_size": np.maximum(size, 0.0),
        "observed_in": observed,
        "anchor_heading": heading,
        "orientation_confidence": float(orientation.get("confidence", 0.0) or 0.0),
        "visibility_method": visibility_method,
    }


def _visible_scannet(
    point_source: np.ndarray,
    corners_source: np.ndarray,
    view: dict[str, Any],
    selection: dict[str, Any],
    image_size: tuple[int, int],
) -> bool:
    pose = np.asarray(view["transform_matrix"], dtype=np.float64)
    rotation = pose[:3, :3]
    camera = rotation.T @ (point_source - pose[:3, 3])
    depth = float(camera[2])
    if depth <= 0.05:
        return False
    intrinsic = np.asarray(view.get("intrinsic"), dtype=np.float64)
    if intrinsic.shape != (3, 3):
        return False
    width, height = image_size
    fx = float(intrinsic[0, 0])
    fy = float(intrinsic[1, 1])
    cx = float(intrinsic[0, 2])
    cy = float(intrinsic[1, 2])
    camera_corners = (rotation.T @ (corners_source - pose[:3, 3]).T).T
    corner_depth = camera_corners[:, 2]
    valid = corner_depth > 0.05
    if not np.any(valid):
        return False
    projected_u = fx * camera_corners[valid, 0] / corner_depth[valid] + cx
    projected_v = fy * camera_corners[valid, 1] / corner_depth[valid] + cy
    return _projected_bbox_is_recognizable(projected_u, projected_v, width, height)


def _visible_scannet_bbox_zbuffer(
    centers_source: list[np.ndarray],
    corners_source: list[np.ndarray],
    views: list[dict[str, Any]],
    image_sizes: list[tuple[int, int]],
) -> list[list[int]]:
    """Estimate object visibility using projected 3D boxes and a proxy z-buffer."""
    observed: list[list[int]] = [[] for _ in centers_source]
    if not centers_source:
        return observed

    for view_index, (view, image_size) in enumerate(zip(views, image_sizes), 1):
        width, height = image_size
        scale = min(1.0, SCANNET_OCCLUSION_RENDER_MAX_DIM / max(width, height))
        render_width = max(int(round(width * scale)), 1)
        render_height = max(int(round(height * scale)), 1)
        scale_x = render_width / width
        scale_y = render_height / height

        pose = np.asarray(view["transform_matrix"], dtype=np.float64)
        intrinsic = np.asarray(view.get("intrinsic"), dtype=np.float64)
        if pose.shape != (4, 4) or intrinsic.shape != (3, 3):
            continue
        rotation = pose[:3, :3]
        fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
        cx, cy = float(intrinsic[0, 2]), float(intrinsic[1, 2])
        depth_buffer = np.full((render_height, render_width), np.inf, dtype=np.float32)
        owner_buffer = np.full((render_height, render_width), -1, dtype=np.int32)
        projections: list[tuple[int, np.ndarray, float, int]] = []

        for object_index, (center, corners) in enumerate(
            zip(centers_source, corners_source)
        ):
            center_camera = rotation.T @ (center - pose[:3, 3])
            center_depth = float(center_camera[2])
            if center_depth <= 0.05:
                continue
            camera_corners = (rotation.T @ (corners - pose[:3, 3]).T).T
            corner_depth = camera_corners[:, 2]
            valid = corner_depth > 0.05
            if not np.any(valid):
                continue
            projected_u = fx * camera_corners[valid, 0] / corner_depth[valid] + cx
            projected_v = fy * camera_corners[valid, 1] / corner_depth[valid] + cy
            if not _projected_bbox_is_recognizable(
                projected_u, projected_v, width, height
            ):
                continue

            points = np.stack(
                [projected_u * scale_x, projected_v * scale_y], axis=1
            )
            points[:, 0] = np.clip(points[:, 0], -render_width, 2 * render_width)
            points[:, 1] = np.clip(points[:, 1], -render_height, 2 * render_height)
            hull = cv2.convexHull(np.rint(points).astype(np.int32))
            if hull is None or len(hull) < 3:
                continue
            mask_u8 = np.zeros((render_height, render_width), dtype=np.uint8)
            cv2.fillConvexPoly(mask_u8, hull, 1)
            projected_pixels = int(mask_u8.sum())
            if projected_pixels == 0:
                continue
            mask = mask_u8.astype(bool)
            closer = mask & (center_depth < depth_buffer)
            depth_buffer[closer] = center_depth
            owner_buffer[closer] = object_index
            projections.append((object_index, mask, center_depth, projected_pixels))

        for object_index, mask, center_depth, projected_pixels in projections:
            tolerance = max(
                SCANNET_DEPTH_TOLERANCE_M,
                0.02 * center_depth,
            )
            visible_mask = mask & (center_depth <= depth_buffer + tolerance)
            hidden_mask = mask & ~visible_mask
            if np.any(hidden_mask):
                # Attached or nested annotations (for example a monitor on a desk)
                # must not suppress each other merely because their box centers have
                # different depths. Restore pixels owned by spatially touching boxes.
                for owner_index in np.unique(owner_buffer[hidden_mask]):
                    if owner_index < 0 or owner_index == object_index:
                        continue
                    if _boxes_spatially_adjacent(
                        corners_source[object_index],
                        corners_source[int(owner_index)],
                        SCANNET_ATTACHED_BOX_GAP_M,
                    ):
                        visible_mask |= mask & (owner_buffer == owner_index)
            visible_pixels = int(visible_mask.sum())
            if visible_pixels == 0:
                continue
            visible_fraction = visible_pixels / projected_pixels
            rows, columns = np.nonzero(visible_mask)
            visible_width = (int(columns.max()) - int(columns.min()) + 1) / scale_x
            visible_height = (int(rows.max()) - int(rows.min()) + 1) / scale_y
            visible_area = visible_pixels / (scale_x * scale_y)
            if (
                visible_fraction >= SCANNET_MIN_VISIBLE_FRACTION
                and max(visible_width, visible_height) >= MIN_PROJECTED_SIDE_PX
                and visible_area >= MIN_PROJECTED_AREA_PX
            ):
                observed[object_index].append(view_index)

    return observed


def _boxes_spatially_adjacent(
    first_corners: np.ndarray,
    second_corners: np.ndarray,
    tolerance: float,
) -> bool:
    first_min = np.min(first_corners, axis=0)
    first_max = np.max(first_corners, axis=0)
    second_min = np.min(second_corners, axis=0)
    second_max = np.max(second_corners, axis=0)
    separation = np.maximum(
        np.maximum(first_min - second_max, second_min - first_max),
        0.0,
    )
    return bool(np.all(separation <= tolerance))


def _visible_ego4d(
    point: np.ndarray,
    corners: np.ndarray,
    view: dict[str, Any],
    image_size: tuple[int, int],
) -> bool:
    center = np.asarray(view["camera_center"], dtype=np.float64)
    forward = _unit(np.asarray(view["camera_forward"], dtype=np.float64))
    down_world = np.array([0.0, 1.0, 0.0])
    right = _unit(np.cross(down_world, forward))
    if np.linalg.norm(right) < 1e-8:
        right = np.array([1.0, 0.0, 0.0])
    down = _unit(np.cross(forward, right))
    delta = point - center
    depth = float(np.dot(delta, forward))
    if depth <= 0.05:
        return False
    width, height = image_size
    corner_delta = corners - center
    corner_depth = corner_delta @ forward
    valid = corner_depth > 0.05
    if not np.any(valid):
        return False
    projected_u = width * 0.5 * (1.0 + (corner_delta[valid] @ right) / corner_depth[valid])
    projected_v = height * 0.5 + width * 0.5 * (corner_delta[valid] @ down) / corner_depth[valid]
    return _projected_bbox_is_recognizable(projected_u, projected_v, width, height)


def _visible_ego4d_bbox_zbuffer(
    centers: list[np.ndarray],
    corners: list[np.ndarray],
    views: list[dict[str, Any]],
    image_sizes: list[tuple[int, int]],
    *,
    depth_tolerance: float,
    attached_box_gap: float,
) -> list[list[int]]:
    """Estimate Ego4D object-object occlusion from pseudo boxes and camera rays."""
    observed: list[list[int]] = [[] for _ in centers]
    if not centers:
        return observed

    for view_index, (view, image_size) in enumerate(zip(views, image_sizes), 1):
        width, height = image_size
        scale = min(1.0, SCANNET_OCCLUSION_RENDER_MAX_DIM / max(width, height))
        render_width = max(int(round(width * scale)), 1)
        render_height = max(int(round(height * scale)), 1)
        scale_x = render_width / width
        scale_y = render_height / height

        camera_center = np.asarray(view.get("camera_center"), dtype=np.float64)
        forward = _unit(np.asarray(view.get("camera_forward"), dtype=np.float64))
        if camera_center.shape != (3,) or forward.shape != (3,) or not np.any(forward):
            continue
        down_world = np.array([0.0, 1.0, 0.0])
        right = _unit(np.cross(down_world, forward))
        if np.linalg.norm(right) < 1e-8:
            right = np.array([1.0, 0.0, 0.0])
        down = _unit(np.cross(forward, right))
        focal = width * 0.5
        depth_buffer = np.full((render_height, render_width), np.inf, dtype=np.float32)
        owner_buffer = np.full((render_height, render_width), -1, dtype=np.int32)
        projections: list[tuple[int, np.ndarray, float, int]] = []

        for object_index, (center, object_corners) in enumerate(zip(centers, corners)):
            center_delta = center - camera_center
            center_depth = float(np.dot(center_delta, forward))
            if center_depth <= 0.05:
                continue
            corner_delta = object_corners - camera_center
            corner_depth = corner_delta @ forward
            valid = corner_depth > 0.05
            if not np.any(valid):
                continue
            projected_u = width * 0.5 + focal * (
                (corner_delta[valid] @ right) / corner_depth[valid]
            )
            projected_v = height * 0.5 + focal * (
                (corner_delta[valid] @ down) / corner_depth[valid]
            )
            if not _projected_bbox_is_recognizable(
                projected_u, projected_v, width, height
            ):
                continue

            points = np.stack(
                [projected_u * scale_x, projected_v * scale_y], axis=1
            )
            points[:, 0] = np.clip(points[:, 0], -render_width, 2 * render_width)
            points[:, 1] = np.clip(points[:, 1], -render_height, 2 * render_height)
            hull = cv2.convexHull(np.rint(points).astype(np.int32))
            if hull is None or len(hull) < 3:
                continue
            mask_u8 = np.zeros((render_height, render_width), dtype=np.uint8)
            cv2.fillConvexPoly(mask_u8, hull, 1)
            projected_pixels = int(mask_u8.sum())
            if projected_pixels == 0:
                continue
            mask = mask_u8.astype(bool)
            closer = mask & (center_depth < depth_buffer)
            depth_buffer[closer] = center_depth
            owner_buffer[closer] = object_index
            projections.append((object_index, mask, center_depth, projected_pixels))

        for object_index, mask, center_depth, projected_pixels in projections:
            tolerance = max(depth_tolerance, 0.02 * center_depth)
            visible_mask = mask & (center_depth <= depth_buffer + tolerance)
            hidden_mask = mask & ~visible_mask
            if np.any(hidden_mask):
                for owner_index in np.unique(owner_buffer[hidden_mask]):
                    if owner_index < 0 or owner_index == object_index:
                        continue
                    if _boxes_spatially_adjacent(
                        corners[object_index],
                        corners[int(owner_index)],
                        attached_box_gap,
                    ):
                        visible_mask |= mask & (owner_buffer == owner_index)
            visible_pixels = int(visible_mask.sum())
            if visible_pixels == 0:
                continue
            visible_fraction = visible_pixels / projected_pixels
            rows, columns = np.nonzero(visible_mask)
            visible_width = (int(columns.max()) - int(columns.min()) + 1) / scale_x
            visible_height = (int(rows.max()) - int(rows.min()) + 1) / scale_y
            visible_area = visible_pixels / (scale_x * scale_y)
            if (
                visible_fraction >= SCANNET_MIN_VISIBLE_FRACTION
                and max(visible_width, visible_height) >= MIN_PROJECTED_SIDE_PX
                and visible_area >= MIN_PROJECTED_AREA_PX
            ):
                observed[object_index].append(view_index)

    return observed


def _bbox_scene_scale(corners: list[np.ndarray]) -> float:
    diagonals = [
        float(np.linalg.norm(np.ptp(item, axis=0)))
        for item in corners
        if item.size > 0 and np.all(np.isfinite(item))
    ]
    return float(np.median(diagonals)) if diagonals else 1.0


def _projected_bbox_is_recognizable(
    projected_u: np.ndarray,
    projected_v: np.ndarray,
    width: int,
    height: int,
) -> bool:
    left = max(float(np.min(projected_u)), 0.0)
    right = min(float(np.max(projected_u)), float(width))
    top = max(float(np.min(projected_v)), 0.0)
    bottom = min(float(np.max(projected_v)), float(height))
    box_width = max(0.0, right - left)
    box_height = max(0.0, bottom - top)
    return (
        max(box_width, box_height) >= MIN_PROJECTED_SIDE_PX
        and box_width * box_height >= MIN_PROJECTED_AREA_PX
    )


def _position_scales(centered: np.ndarray, objects: list[dict[str, Any]]) -> np.ndarray:
    q10, q90 = np.quantile(centered, [0.10, 0.90], axis=0)
    spread = 0.5 * (q90 - q10)
    median_size = np.median(np.stack([item["anchor_size"] for item in objects]), axis=0)
    return np.maximum.reduce([spread, median_size * 2.0, np.full(3, 1e-3)])


def _size_thresholds(
    objects: list[dict[str, Any]], source: str
) -> list[tuple[float, float]]:
    if source == "scannetpp":
        return [SCANNET_SIZE_THRESHOLDS_M] * 3
    sizes = np.stack([item["anchor_size"] for item in objects])
    thresholds: list[tuple[float, float]] = []
    for axis in range(3):
        low, high = np.quantile(sizes[:, axis], [1.0 / 3.0, 2.0 / 3.0])
        if high <= low:
            high = low + max(abs(float(low)) * 0.1, 1e-6)
        thresholds.append((float(low), float(high)))
    return thresholds


def _position_code(value: float, scale: float) -> int:
    normalized = value / max(scale, 1e-8)
    magnitude = abs(normalized)
    if magnitude <= POSITION_NEAR_THRESHOLD:
        return 0
    return int(math.copysign(1 if magnitude <= POSITION_FAR_THRESHOLD else 2, normalized))


def _size_code(value: float, thresholds: tuple[float, float]) -> int:
    if value <= thresholds[0]:
        return 1
    if value <= thresholds[1]:
        return 2
    return 3


def _heading_code(item: dict[str, Any]) -> tuple[dict[str, int] | None, bool]:
    heading = item.get("anchor_heading")
    size = item["anchor_size"]
    horizontal_min = max(min(float(size[0]), float(size[2])), 1e-8)
    aspect = max(float(size[0]), float(size[2])) / horizontal_min
    evaluable = bool(
        heading is not None
        and item["orientation_confidence"] >= MIN_HEADING_CONFIDENCE
        and aspect >= MIN_HEADING_HORIZONTAL_ASPECT
    )
    if not evaluable:
        return None, False
    horizontal = np.asarray([heading[0], heading[2]], dtype=np.float64)
    horizontal = _unit(horizontal)
    candidates = sorted(
        ((x, z) for x in (-1, 0, 1) for z in (-1, 0, 1) if (x, z) != (0, 0))
    )
    x, z = max(candidates, key=lambda candidate: float(np.dot(horizontal, _unit(np.asarray(candidate)))))
    return {"x": int(x), "y": 0, "z": int(z)}, True


def _object_corners(obj: dict[str, Any]) -> np.ndarray | None:
    bbox = obj.get("bbox_3d", {})
    aabb = bbox.get("aabb") if isinstance(bbox, dict) else None
    if not isinstance(aabb, dict) or "min" not in aabb or "max" not in aabb:
        return None
    minimum = np.asarray(aabb["min"], dtype=np.float64)
    maximum = np.asarray(aabb["max"], dtype=np.float64)
    if minimum.shape != (3,) or maximum.shape != (3,) or not np.all(np.isfinite([minimum, maximum])):
        return None
    return np.asarray(
        [[x, y, z] for x in (minimum[0], maximum[0]) for y in (minimum[1], maximum[1]) for z in (minimum[2], maximum[2])],
        dtype=np.float64,
    )


def _object_heading(obj: dict[str, Any]) -> np.ndarray | None:
    orientation = obj.get("orientation_3d")
    if not isinstance(orientation, dict) or not orientation.get("available"):
        return None
    forward = np.asarray(orientation.get("forward"), dtype=np.float64)
    if forward.shape != (3,) or not np.all(np.isfinite(forward)) or np.linalg.norm(forward) < 1e-8:
        return None
    return _unit(forward)


def _transform_points(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    homogeneous = np.concatenate([points, np.ones((len(points), 1))], axis=1)
    return (matrix @ homogeneous.T).T[:, :3]


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-12 else np.zeros_like(vector)


def _image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        return image.size


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _verify_sha256(path: Path, expected: Any) -> None:
    if not expected:
        return
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != expected:
        raise ValueError(f"Frozen input changed after manifest creation: {path}")
