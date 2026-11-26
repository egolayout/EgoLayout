#!/usr/bin/env python3
"""Select ScanNet++ DSLR views that geometrically overlap iPhone View 1."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
MIN_PROJECTED_SIDE_PX = 16.0
MIN_PROJECTED_AREA_PX = 256.0

# Official Nerfstudio DSLR poses use an OpenGL camera and a Z-down world.
WORLD_OPENGL_TO_SCANNET = np.diag([1.0, 1.0, -1.0, 1.0])
CAMERA_OPENCV_TO_OPENGL = np.diag([1.0, -1.0, -1.0, 1.0])


def _anchor_frustum_points(
    *, pose: np.ndarray, intrinsic: np.ndarray, width: int, height: int
) -> np.ndarray:
    u = np.linspace(0.1 * width, 0.9 * width, 5)
    v = np.linspace(0.1 * height, 0.9 * height, 4)
    pixels = np.asarray([[x, y, 1.0] for y in v for x in u], dtype=np.float64)
    rays = pixels @ np.linalg.inv(intrinsic).T
    points_camera = np.concatenate([rays * depth for depth in (1.0, 2.0, 3.5, 5.0)])
    return points_camera @ pose[:3, :3].T + pose[:3, 3]


def _points_in_views(
    *,
    points: np.ndarray,
    poses: np.ndarray,
    intrinsics: np.ndarray,
    widths: np.ndarray,
    heights: np.ndarray,
) -> np.ndarray:
    delta = points[None] - poses[:, None, :3, 3]
    camera = np.einsum("mnj,mjk->mnk", delta, poses[:, :3, :3])
    depth = camera[:, :, 2]
    u = intrinsics[:, None, 0, 0] * camera[:, :, 0] / np.maximum(depth, 1e-12)
    u += intrinsics[:, None, 0, 2]
    v = intrinsics[:, None, 1, 1] * camera[:, :, 1] / np.maximum(depth, 1e-12)
    v += intrinsics[:, None, 1, 2]
    return (
        (depth > 0.05)
        & (u >= 0.0)
        & (u < widths[:, None])
        & (v >= 0.0)
        & (v < heights[:, None])
    )


def _load_object_corners_source(scene_dir: Path) -> np.ndarray:
    objects_path = scene_dir / "objects_oriented.json"
    metadata_path = scene_dir / "scannetpp_metadata.json"
    objects = json.loads(objects_path.read_text(encoding="utf-8")).get("objects", [])
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    source_to_canonical = np.asarray(
        metadata["coordinate_alignment"]["source_to_canonical"], dtype=np.float64
    )
    canonical_to_source = np.linalg.inv(source_to_canonical)
    corners: list[np.ndarray] = []
    for obj in objects:
        aabb = obj.get("bbox_3d", {}).get("aabb", {})
        minimum = np.asarray(aabb.get("min"), dtype=np.float64)
        maximum = np.asarray(aabb.get("max"), dtype=np.float64)
        if (
            minimum.shape != (3,)
            or maximum.shape != (3,)
            or not np.all(np.isfinite([minimum, maximum]))
        ):
            continue
        canonical = np.asarray(
            [
                [x, y, z]
                for x in (minimum[0], maximum[0])
                for y in (minimum[1], maximum[1])
                for z in (minimum[2], maximum[2])
            ],
            dtype=np.float64,
        )
        homogeneous = np.concatenate([canonical, np.ones((8, 1))], axis=1)
        corners.append((canonical_to_source @ homogeneous.T).T[:, :3])
    return np.stack(corners) if corners else np.empty((0, 8, 3), dtype=np.float64)


def _visible_boxes(
    *,
    corners: np.ndarray,
    poses: np.ndarray,
    intrinsics: np.ndarray,
    widths: np.ndarray,
    heights: np.ndarray,
) -> np.ndarray:
    if len(corners) == 0:
        return np.zeros((len(poses), 0), dtype=bool)
    delta = corners[None] - poses[:, None, None, :3, 3]
    camera = np.einsum("moqj,mjk->moqk", delta, poses[:, :3, :3])
    depth = camera[:, :, :, 2]
    valid = depth > 0.05
    safe_depth = np.maximum(depth, 1e-12)
    u = intrinsics[:, None, None, 0, 0] * camera[:, :, :, 0] / safe_depth
    u += intrinsics[:, None, None, 0, 2]
    v = intrinsics[:, None, None, 1, 1] * camera[:, :, :, 1] / safe_depth
    v += intrinsics[:, None, None, 1, 2]
    min_u = np.where(valid, u, np.inf).min(axis=2)
    max_u = np.where(valid, u, -np.inf).max(axis=2)
    min_v = np.where(valid, v, np.inf).min(axis=2)
    max_v = np.where(valid, v, -np.inf).max(axis=2)
    box_width = np.maximum(
        0.0,
        np.minimum(max_u, widths[:, None]) - np.maximum(min_u, 0.0),
    )
    box_height = np.maximum(
        0.0,
        np.minimum(max_v, heights[:, None]) - np.maximum(min_v, 0.0),
    )
    return (
        valid.any(axis=2)
        & (np.maximum(box_width, box_height) >= MIN_PROJECTED_SIDE_PX)
        & (box_width * box_height >= MIN_PROJECTED_AREA_PX)
    )


def _validate_camera(
    pose: np.ndarray, intrinsic: np.ndarray, width: int, height: int
) -> None:
    if pose.shape != (4, 4) or intrinsic.shape != (3, 3):
        raise ValueError(f"Invalid camera arrays: {pose.shape}, {intrinsic.shape}")
    if not np.all(np.isfinite(pose)) or not np.all(np.isfinite(intrinsic)):
        raise ValueError("Camera arrays contain non-finite values")
    if width < 1 or height < 1 or intrinsic[0, 0] <= 0 or intrinsic[1, 1] <= 0:
        raise ValueError("Invalid camera dimensions or focal length")


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-12 else np.zeros_like(vector)
