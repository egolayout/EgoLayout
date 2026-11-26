"""Coordinate conversion for Orient-Anything-V2 predictions."""

from __future__ import annotations

from typing import Any


# Extracted from the fixed camera in the official axis_render.blend. Blender
# camera coordinates are (right, up, back); OpenCV uses (right, down, forward).
OA_TO_OPENCV_BASIS = (
    (0.0, 1.0, 0.0),
    (0.0, 0.0, -1.0),
    (-1.0, 0.0, 0.0),
)


def rotation_oa_to_opencv(rotation: Any, np: Any) -> Any:
    """Convert an OA object-to-Blender-world rotation to OpenCV camera axes."""

    rotation = np.asarray(rotation, dtype=float)
    if rotation.shape != (3, 3):
        raise ValueError(f"Orient-Anything rotation must have shape [3,3], got {rotation.shape}.")
    basis = np.asarray(OA_TO_OPENCV_BASIS, dtype=float)
    converted = basis @ rotation

    left, _, right_t = np.linalg.svd(converted)
    converted = left @ right_t
    if float(np.linalg.det(converted)) < 0.0:
        left[:, -1] *= -1.0
        converted = left @ right_t
    return converted
