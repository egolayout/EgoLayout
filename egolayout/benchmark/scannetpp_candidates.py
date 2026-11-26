#!/usr/bin/env python3
"""Build a small, camera-aware ScanNet++ iPhone candidate set."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import cv2
import numpy as np

from .view_coverage import (
    _anchor_frustum_points,
    _load_object_corners_source,
    _points_in_views,
    _unit,
    _validate_camera,
    _visible_boxes,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-root", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-root", "--output-dir", type=Path, required=True)
    parser.add_argument("--scenes", nargs="+", help="Scene IDs; defaults to annotated scenes in the processed root")
    parser.add_argument("--candidate-count", type=int, default=10)
    parser.add_argument("--max-sampled-frames", type=int, default=360)
    parser.add_argument("--max-distance-m", type=float, default=2.5)
    parser.add_argument("--output-width", type=int, default=1280)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--sharpness-window", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 1 <= args.candidate_count <= 10:
        raise ValueError("--candidate-count must be in [1, 10]")
    if args.max_sampled_frames < args.candidate_count:
        raise ValueError("--max-sampled-frames is too small")
    if args.sharpness_window < 0:
        raise ValueError("--sharpness-window must be non-negative")

    root = args.output_root.resolve()
    scenes_root, manifests_root = root / "scenes", root / "manifests"
    scenes_root.mkdir(parents=True, exist_ok=True)
    manifests_root.mkdir(exist_ok=True)
    scenes = args.scenes or sorted(path.parent.name for path in args.processed_root.glob("*/scannetpp_metadata.json"))
    if not scenes:
        raise ValueError("No annotated ScanNet++ scenes found.")
    for scene_id in dict.fromkeys(scenes):
        if not scene_id or Path(scene_id).name != scene_id or scene_id in {".", ".."}:
            raise ValueError(f"Invalid scene ID: {scene_id}")
        destination = scenes_root / scene_id
        manifest_path = manifests_root / f"{scene_id}.json"
        if destination.is_dir() and manifest_path.is_file():
            continue
        with TemporaryDirectory(prefix=f".{scene_id}-", dir=root) as work:
            work = Path(work)
            images = work / "images"
            images.mkdir()
            record = _process_scene(
                scene_id=scene_id, processed_root=args.processed_root, raw_root=args.raw_root,
                output_dir=images, candidate_count=args.candidate_count,
                max_sampled_frames=args.max_sampled_frames, max_distance_m=args.max_distance_m,
                output_width=args.output_width, jpeg_quality=args.jpeg_quality,
                sharpness_window=args.sharpness_window,
            )
            payload = {
                "version": 2, "selection_method": "iphone_view1_geometry_pose_diversity_sharpness_v2",
                "scene_count": 1, "image_count": 1 + record["actual_candidate_count"],
                "scenes": [record],
            }
            temporary = work / "manifest.json"
            temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            if not destination.exists():
                images.replace(destination)
            elif sorted(path.name for path in images.iterdir()) != sorted(path.name for path in destination.iterdir()):
                raise ValueError(f"Existing candidate images do not match regenerated filenames: {destination}")
            temporary.replace(manifest_path)
        print(f"{scene_id}: {record['actual_candidate_count']} candidates", flush=True)


def _process_scene(
    *,
    scene_id: str,
    processed_root: Path,
    raw_root: Path,
    output_dir: Path,
    candidate_count: int,
    max_sampled_frames: int,
    max_distance_m: float,
    output_width: int,
    jpeg_quality: int,
    sharpness_window: int,
) -> dict[str, Any]:
    scene_dir = processed_root / scene_id
    video_path = raw_root / scene_id / "iphone/rgb.mkv"
    pose_path = raw_root / scene_id / "iphone/pose_intrinsic_imu.json"
    if not video_path.is_file() or not pose_path.is_file():
        raise FileNotFoundError(f"Missing iPhone assets for {scene_id}")

    pose_payload = json.loads(pose_path.read_text(encoding="utf-8"))
    frame_zero = pose_payload.get("frame_000000")
    if not isinstance(frame_zero, dict):
        raise ValueError(f"Missing frame_000000 pose for {scene_id}")
    anchor_pose = np.asarray(frame_zero["aligned_pose"], dtype=np.float64)
    anchor_intrinsic = np.asarray(frame_zero["intrinsic"], dtype=np.float64)

    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise OSError(f"Failed to open {video_path}")
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if frame_count < 2 or fps <= 0 or width < 1 or height < 1:
            raise ValueError(f"Invalid video metadata for {scene_id}")
        _validate_camera(anchor_pose, anchor_intrinsic, width, height)

        sampled_indices = _sample_frame_indices(
            frame_count=frame_count,
            fps=fps,
            max_sampled_frames=max_sampled_frames,
        )
        candidates = _load_pose_candidates(
            sampled_indices=sampled_indices,
            pose_payload=pose_payload,
        )
        selected, diagnostics = _rank_candidates(
            candidates=candidates,
            anchor_pose=anchor_pose,
            anchor_intrinsic=anchor_intrinsic,
            width=width,
            height=height,
            object_corners=_load_object_corners_source(scene_dir),
            candidate_count=candidate_count,
            max_distance_m=max_distance_m,
            fps=fps,
        )
        selected = _refine_candidates_for_sharpness(
            capture=capture,
            selected=selected,
            pose_payload=pose_payload,
            frame_count=frame_count,
            window=sharpness_window,
            anchor_pose=anchor_pose,
            anchor_intrinsic=anchor_intrinsic,
            width=width,
            height=height,
            object_corners=_load_object_corners_source(scene_dir),
            max_distance_m=max_distance_m,
            fps=fps,
        )
        gains = [item["sharpness_gain"] for item in selected]
        diagnostics["sharpness_replacements"] = sum(
            item["frame_index"] != item["coarse_frame_index"] for item in selected
        )
        diagnostics["mean_sharpness_gain"] = float(np.mean(gains))

        image, anchor_size, scale_xy = _decode_frame(capture=capture, frame_index=0, output_width=output_width)
        anchor_output = f"{scene_id}-view1-frame_000000.jpg"
        if not cv2.imwrite(str(output_dir / anchor_output), image, [int(cv2.IMWRITE_JPEG_QUALITY), 90]):
            raise OSError(f"Failed to write {anchor_output}")
        anchor_output_intrinsic = _scale_intrinsic(anchor_intrinsic, *scale_xy)

        output_candidates: list[dict[str, Any]] = []
        for candidate in selected:
            frame_index = candidate.pop("frame_index")
            image, output_size, scale_xy = _decode_frame(
                capture=capture,
                frame_index=frame_index,
                output_width=output_width,
            )
            output_file = f"{scene_id}-frame_{frame_index:06d}.jpg"
            if not cv2.imwrite(
                str(output_dir / output_file),
                image,
                [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality],
            ):
                raise OSError(f"Failed to write {output_file}")
            output_intrinsic = _scale_intrinsic(
                np.asarray(candidate.pop("intrinsic"), dtype=np.float64),
                scale_xy[0],
                scale_xy[1],
            )
            output_candidates.append(
                {
                    "role": "candidate",
                    "output_file": output_file,
                    "frame_index": frame_index,
                    "output_size": list(output_size),
                    "intrinsic": output_intrinsic.tolist(),
                    **candidate,
                }
            )
    finally:
        capture.release()

    return {
        "scene_id": scene_id,
        "video_path": str(video_path.resolve()),
        "pose_path": str(pose_path.resolve()),
        "video": {
            "frame_count": frame_count,
            "fps": fps,
            "source_size": [width, height],
        },
        "anchor": {
            "role": "anchor",
            "output_file": anchor_output,
            "frame_index": 0,
            "transform_matrix": anchor_pose.tolist(),
            "intrinsic": anchor_output_intrinsic.tolist(),
            "output_size": list(anchor_size),
        },
        "sampled_pose_frames": len(candidates),
        "actual_candidate_count": len(output_candidates),
        "diagnostics": diagnostics,
        "candidates": output_candidates,
    }


def _sample_frame_indices(
    *, frame_count: int, fps: float, max_sampled_frames: int
) -> list[int]:
    minimum_index = max(1, int(round(fps)))
    if minimum_index >= frame_count:
        minimum_index = 1
    count = min(max_sampled_frames, frame_count - minimum_index)
    return sorted(
        set(
            int(value)
            for value in np.linspace(minimum_index, frame_count - 1, count)
        )
    )


def _load_pose_candidates(
    *, sampled_indices: list[int], pose_payload: dict[str, Any]
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for frame_index in sampled_indices:
        record = pose_payload.get(f"frame_{frame_index:06d}")
        if not isinstance(record, dict):
            continue
        if "aligned_pose" not in record or "intrinsic" not in record:
            continue
        pose = np.asarray(record["aligned_pose"], dtype=np.float64)
        intrinsic = np.asarray(record["intrinsic"], dtype=np.float64)
        if (
            pose.shape != (4, 4)
            or intrinsic.shape != (3, 3)
            or not np.all(np.isfinite(pose))
            or not np.all(np.isfinite(intrinsic))
        ):
            continue
        candidates.append(
            {
                "frame_index": frame_index,
                "pose": pose,
                "intrinsic": intrinsic,
            }
        )
    return candidates


def _rank_candidates(
    *,
    candidates: list[dict[str, Any]],
    anchor_pose: np.ndarray,
    anchor_intrinsic: np.ndarray,
    width: int,
    height: int,
    object_corners: np.ndarray,
    candidate_count: int,
    max_distance_m: float,
    fps: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if len(candidates) < candidate_count:
        raise ValueError(f"Only {len(candidates)} sampled poses are valid")
    poses = np.stack([item["pose"] for item in candidates])
    intrinsics = np.stack([item["intrinsic"] for item in candidates])
    frame_indices = np.asarray([item["frame_index"] for item in candidates])
    widths = np.full(len(candidates), width, dtype=np.float64)
    heights = np.full(len(candidates), height, dtype=np.float64)
    centers = poses[:, :3, 3]
    forwards = poses[:, :3, 2]
    anchor_center = anchor_pose[:3, 3]
    anchor_forward = _unit(anchor_pose[:3, 2])
    distances = np.linalg.norm(centers - anchor_center, axis=1)
    forward_angles = np.degrees(
        np.arccos(np.clip(forwards @ anchor_forward, -1.0, 1.0))
    )

    frustum_points = _anchor_frustum_points(
        pose=anchor_pose,
        intrinsic=anchor_intrinsic,
        width=width,
        height=height,
    )
    frustum_overlap = _points_in_views(
        points=frustum_points,
        poses=poses,
        intrinsics=intrinsics,
        widths=widths,
        heights=heights,
    ).mean(axis=1)

    if len(object_corners):
        anchor_visible = _visible_boxes(
            corners=object_corners,
            poses=anchor_pose[None],
            intrinsics=anchor_intrinsic[None],
            widths=np.asarray([width]),
            heights=np.asarray([height]),
        )[0]
        visible_corners = object_corners[anchor_visible]
    else:
        visible_corners = object_corners
    if len(visible_corners):
        visible = _visible_boxes(
            corners=visible_corners,
            poses=poses,
            intrinsics=intrinsics,
            widths=widths,
            heights=heights,
        )
        shared_counts = visible.sum(axis=1)
        object_coverage = shared_counts / len(visible_corners)
        target = np.median(visible_corners.mean(axis=1), axis=0)
    else:
        shared_counts = np.zeros(len(candidates), dtype=np.int64)
        object_coverage = np.zeros(len(candidates), dtype=np.float64)
        target = anchor_center + 2.0 * anchor_forward

    target_directions = target[None] - centers
    target_directions /= np.maximum(
        np.linalg.norm(target_directions, axis=1, keepdims=True), 1e-12
    )
    target_facing = np.clip(np.sum(forwards * target_directions, axis=1), 0.0, 1.0)
    anchor_target_ray = _unit(anchor_center - target)
    candidate_target_rays = centers - target[None]
    candidate_target_rays /= np.maximum(
        np.linalg.norm(candidate_target_rays, axis=1, keepdims=True), 1e-12
    )
    baseline_angles = np.degrees(
        np.arccos(np.clip(candidate_target_rays @ anchor_target_ray, -1.0, 1.0))
    )
    viewpoint_diversity = (
        0.7 * _diversity_curve(baseline_angles)
        + 0.3 * _diversity_curve(forward_angles)
    )
    distance_score = np.exp(-distances / 1.5)
    temporal_score = np.minimum(frame_indices / max(fps * 10.0, 1.0), 1.0)
    if len(visible_corners):
        base_scores = (
            0.34 * object_coverage
            + 0.22 * frustum_overlap
            + 0.17 * target_facing
            + 0.19 * viewpoint_diversity
            + 0.06 * distance_score
            + 0.02 * temporal_score
        )
    else:
        base_scores = (
            0.38 * frustum_overlap
            + 0.23 * target_facing
            + 0.27 * viewpoint_diversity
            + 0.10 * distance_score
            + 0.02 * temporal_score
        )

    pose_changed = (
        (distances >= 0.20)
        | (forward_angles >= 12.0)
        | (baseline_angles >= 8.0)
    )
    overlap_ok = (object_coverage >= 0.15) | (frustum_overlap >= 0.30)
    tiers = [
        np.flatnonzero((distances <= max_distance_m) & pose_changed & overlap_ok),
        np.flatnonzero((distances <= max_distance_m * 1.5) & pose_changed & overlap_ok),
        np.flatnonzero(pose_changed & overlap_ok),
        np.arange(len(candidates)),
    ]
    eligible = next((tier for tier in tiers if len(tier) >= candidate_count), tiers[-1])
    selected_indices = _select_diverse_indices(
        eligible=eligible,
        base_scores=base_scores,
        centers=centers,
        forwards=forwards,
        frame_indices=frame_indices,
        fps=fps,
        count=candidate_count,
    )

    output: list[dict[str, Any]] = []
    for rank, index in enumerate(selected_indices, start=1):
        output.append(
            {
                "rank": rank,
                "frame_index": int(frame_indices[index]),
                "intrinsic": intrinsics[index].tolist(),
                "transform_matrix": poses[index].tolist(),
                "camera_center": centers[index].tolist(),
                "camera_forward": forwards[index].tolist(),
                "distance_from_view1_m": float(distances[index]),
                "forward_angle_from_view1_deg": float(forward_angles[index]),
                "object_baseline_angle_deg": float(baseline_angles[index]),
                "viewpoint_diversity": float(viewpoint_diversity[index]),
                "view1_frustum_overlap": float(frustum_overlap[index]),
                "shared_projected_objects": int(shared_counts[index]),
                "view1_projected_objects": int(len(visible_corners)),
                "object_coverage": float(object_coverage[index]),
                "target_facing_score": float(target_facing[index]),
                "base_score": float(base_scores[index]),
            }
        )
    diagnostics = {
        "valid_sampled_frames": len(candidates),
        "eligible_tier_size": int(len(eligible)),
        "view1_projected_objects": int(len(visible_corners)),
        "target_point_source": target.tolist(),
    }
    return output, diagnostics


def _diversity_curve(angles: np.ndarray) -> np.ndarray:
    rise = np.clip(angles / 35.0, 0.0, 1.0)
    fall = np.exp(-np.maximum(angles - 130.0, 0.0) / 25.0)
    return rise * fall


def _select_diverse_indices(
    *,
    eligible: np.ndarray,
    base_scores: np.ndarray,
    centers: np.ndarray,
    forwards: np.ndarray,
    frame_indices: np.ndarray,
    fps: float,
    count: int,
) -> list[int]:
    selected: list[int] = []
    remaining = set(map(int, eligible))
    while remaining and len(selected) < count:
        best_index = -1
        best_score = -math.inf
        for index in remaining:
            score = float(base_scores[index])
            if selected:
                position_delta = np.linalg.norm(centers[selected] - centers[index], axis=1)
                direction_delta = np.degrees(
                    np.arccos(np.clip(forwards[selected] @ forwards[index], -1.0, 1.0))
                )
                temporal_delta = np.abs(frame_indices[selected] - frame_indices[index])
                pose_redundancy = np.exp(-position_delta / 0.25) * np.exp(
                    -direction_delta / 10.0
                )
                time_redundancy = np.exp(-temporal_delta / max(fps * 1.5, 1.0))
                redundancy = np.max(0.75 * pose_redundancy + 0.25 * time_redundancy)
                score -= 0.12 * float(redundancy)
            if score > best_score:
                best_score = score
                best_index = index
        selected.append(best_index)
        remaining.remove(best_index)
    return selected


def _refine_candidates_for_sharpness(
    *,
    capture: cv2.VideoCapture,
    selected: list[dict[str, Any]],
    pose_payload: dict[str, Any],
    frame_count: int,
    window: int,
    anchor_pose: np.ndarray,
    anchor_intrinsic: np.ndarray,
    width: int,
    height: int,
    object_corners: np.ndarray,
    max_distance_m: float,
    fps: float,
) -> list[dict[str, Any]]:
    refined: list[dict[str, Any]] = []
    used_frame_indices: set[int] = set()
    if len(object_corners):
        anchor_visible = _visible_boxes(
            corners=object_corners,
            poses=anchor_pose[None],
            intrinsics=anchor_intrinsic[None],
            widths=np.asarray([width]),
            heights=np.asarray([height]),
        )[0]
        visible_corners = object_corners[anchor_visible]
    else:
        visible_corners = object_corners
    target = (
        np.median(visible_corners.mean(axis=1), axis=0)
        if len(visible_corners)
        else anchor_pose[:3, 3] + 2.0 * _unit(anchor_pose[:3, 2])
    )
    anchor_forward = _unit(anchor_pose[:3, 2])
    anchor_target_ray = _unit(anchor_pose[:3, 3] - target)
    for coarse in selected:
        coarse_frame_index = int(coarse["frame_index"])
        coarse_pose = np.asarray(coarse["transform_matrix"], dtype=np.float64)
        coarse_forward = _unit(coarse_pose[:3, 2])
        allowed_anchor_distance = max(
            max_distance_m,
            float(coarse["distance_from_view1_m"]) + 0.05,
        )
        first_frame = max(1, coarse_frame_index - window)
        last_frame = min(frame_count - 1, coarse_frame_index + window)
        capture.set(cv2.CAP_PROP_POS_FRAMES, first_frame)

        local_records: list[dict[str, Any]] = []
        for frame_index in range(first_frame, last_frame + 1):
            success, image = capture.read()
            if not success or image is None:
                continue
            pose_record = pose_payload.get(f"frame_{frame_index:06d}")
            if not isinstance(pose_record, dict):
                continue
            if "aligned_pose" not in pose_record or "intrinsic" not in pose_record:
                continue
            pose = np.asarray(pose_record["aligned_pose"], dtype=np.float64)
            intrinsic = np.asarray(pose_record["intrinsic"], dtype=np.float64)
            if (
                pose.shape != (4, 4)
                or intrinsic.shape != (3, 3)
                or not np.all(np.isfinite(pose))
                or not np.all(np.isfinite(intrinsic))
            ):
                continue

            candidate_forward = _unit(pose[:3, 2])
            local_distance = float(np.linalg.norm(pose[:3, 3] - coarse_pose[:3, 3]))
            local_angle = math.degrees(
                math.acos(
                    float(np.clip(candidate_forward @ coarse_forward, -1.0, 1.0))
                )
            )
            anchor_distance = float(
                np.linalg.norm(pose[:3, 3] - anchor_pose[:3, 3])
            )
            anchor_forward_angle = math.degrees(
                math.acos(
                    float(np.clip(candidate_forward @ anchor_forward, -1.0, 1.0))
                )
            )
            target_ray = _unit(pose[:3, 3] - target)
            baseline_angle = math.degrees(
                math.acos(
                    float(np.clip(target_ray @ anchor_target_ray, -1.0, 1.0))
                )
            )
            pose_changed_from_view1 = (
                anchor_distance >= 0.20
                or anchor_forward_angle >= 12.0
                or baseline_angle >= 8.0
            )
            if (
                local_distance > 0.15
                or local_angle > 8.0
                or anchor_distance > allowed_anchor_distance
                or not pose_changed_from_view1
            ):
                continue
            local_records.append(
                {
                    "frame_index": frame_index,
                    "pose": pose,
                    "intrinsic": intrinsic,
                    "sharpness_score": _measure_sharpness(image),
                }
            )

        if not local_records:
            raise RuntimeError(
                f"No valid sharpness-neighborhood frames around {coarse_frame_index}"
            )
        if len(visible_corners):
            local_poses = np.stack([item["pose"] for item in local_records])
            local_intrinsics = np.stack(
                [item["intrinsic"] for item in local_records]
            )
            local_visible = _visible_boxes(
                corners=visible_corners,
                poses=local_poses,
                intrinsics=local_intrinsics,
                widths=np.full(len(local_records), width),
                heights=np.full(len(local_records), height),
            )
            for item, coverage in zip(
                local_records, local_visible.mean(axis=1), strict=True
            ):
                item["object_coverage"] = float(coverage)
        original = next(
            (
                item
                for item in local_records
                if item["frame_index"] == coarse_frame_index
            ),
            None,
        )
        minimum_coverage = max(
            0.15, float(coarse["object_coverage"]) - 0.10
        )
        available = [
            item
            for item in local_records
            if item["frame_index"] not in used_frame_indices
            and (
                not len(visible_corners)
                or item["object_coverage"] >= minimum_coverage
            )
        ]
        if not available:
            available = [
                item
                for item in local_records
                if item["frame_index"] not in used_frame_indices
            ]
        if not available:
            available = local_records
        chosen = max(available, key=lambda item: item["sharpness_score"])
        original_score = (
            float(original["sharpness_score"])
            if original is not None
            else float(chosen["sharpness_score"])
        )
        scored, _ = _rank_candidates(
            candidates=[
                {
                    "frame_index": chosen["frame_index"],
                    "pose": chosen["pose"],
                    "intrinsic": chosen["intrinsic"],
                }
            ],
            anchor_pose=anchor_pose,
            anchor_intrinsic=anchor_intrinsic,
            width=width,
            height=height,
            object_corners=object_corners,
            candidate_count=1,
            max_distance_m=max_distance_m,
            fps=fps,
        )
        output = scored[0]
        output["rank"] = int(coarse["rank"])
        output["coarse_frame_index"] = coarse_frame_index
        output["sharpness_score"] = float(chosen["sharpness_score"])
        output["coarse_sharpness_score"] = original_score
        output["sharpness_gain"] = float(
            chosen["sharpness_score"] / max(original_score, 1e-9)
        )
        output["sharpness_tested_frames"] = len(local_records)
        refined.append(output)
        used_frame_indices.add(int(chosen["frame_index"]))

    refined.sort(key=lambda item: item["rank"])
    return refined


def _measure_sharpness(image: np.ndarray, *, thumbnail_width: int = 384) -> float:
    height, width = image.shape[:2]
    if width > thumbnail_width:
        scale = thumbnail_width / width
        image = cv2.resize(
            image,
            (thumbnail_width, max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian_variance = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    low, high = np.percentile(gray, [5.0, 95.0])
    contrast_weight = 0.5 + 0.5 * min(max(float(high - low) / 64.0, 0.0), 1.0)
    return laplacian_variance * contrast_weight


def _decode_frame(
    *, capture: cv2.VideoCapture, frame_index: int, output_width: int
) -> tuple[np.ndarray, tuple[int, int], tuple[float, float]]:
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    success, image = capture.read()
    if not success or image is None:
        raise OSError(f"Failed to decode frame {frame_index}")
    source_height, source_width = image.shape[:2]
    scale = min(1.0, output_width / source_width)
    output_size = (int(round(source_width * scale)), int(round(source_height * scale)))
    if scale < 1.0:
        image = cv2.resize(image, output_size, interpolation=cv2.INTER_AREA)
    return image, output_size, (output_size[0] / source_width, output_size[1] / source_height)


def _scale_intrinsic(
    intrinsic: np.ndarray, scale_x: float, scale_y: float
) -> np.ndarray:
    output = intrinsic.copy()
    output[0, :] *= scale_x
    output[1, :] *= scale_y
    return output


if __name__ == "__main__":
    main()
