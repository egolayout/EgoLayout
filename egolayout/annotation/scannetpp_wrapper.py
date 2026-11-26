"""Import ScanNet++ aligned mesh geometry and instance annotations.

The ScanNet++ branch uses dataset ground truth instead of predicting geometry
and tracks.  It converts the aligned scan coordinates to the project's
camera-relative convention: +X right, +Y down (gravity), and +Z horizontal
first-view forward, with the first camera center at the origin.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


SCANNETPP_IMPORT_VERSION = 1
PLY_SCALAR_DTYPES = {
    "char": "i1",
    "uchar": "u1",
    "int8": "i1",
    "uint8": "u1",
    "short": "<i2",
    "ushort": "<u2",
    "int16": "<i2",
    "uint16": "<u2",
    "int": "<i4",
    "uint": "<u4",
    "int32": "<i4",
    "uint32": "<u4",
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "float64": "<f8",
}


def run_scannetpp(
    scene_dir: str | Path,
    output_dir: str | Path,
    objects_output_path: str | Path | None = None,
    instance_classes_path: str | Path | None = None,
    label_policy: str = "official_instances",
    min_instance_vertices: int = 20,
    max_scene_points: int = 200_000,
) -> dict[str, Any]:
    """Import one ScanNet++ scene and write pipeline-compatible object geometry."""

    np = _load_numpy()
    scene_dir = Path(scene_dir).resolve()
    output_dir = Path(output_dir).resolve()
    objects_output_path = Path(objects_output_path or output_dir.parent / "objects.json").resolve()
    paths = _validate_scene(scene_dir)
    if label_policy not in {"official_instances", "all"}:
        raise ValueError("label_policy must be 'official_instances' or 'all'.")
    if min_instance_vertices < 1:
        raise ValueError("min_instance_vertices must be at least 1.")
    if max_scene_points < 1:
        raise ValueError("max_scene_points must be at least 1.")

    output_dir.mkdir(parents=True, exist_ok=True)
    objects_output_path.parent.mkdir(parents=True, exist_ok=True)

    vertices, colors, ply_metadata = _read_binary_ply_vertices(paths["mesh"], np=np)
    segments_payload = _load_json(paths["segments"])
    annotations_payload = _load_json(paths["annotations"])
    pose_payload = _load_json(paths["poses"])

    segment_indices = np.asarray(segments_payload.get("segIndices"), dtype=np.int64)
    if segment_indices.shape != (vertices.shape[0],):
        raise ValueError(
            "segments.json segIndices must contain one entry per mesh vertex: "
            f"{segment_indices.shape} vs {vertices.shape[0]} vertices."
        )
    groups = annotations_payload.get("segGroups")
    if not isinstance(groups, list):
        raise ValueError("segments_anno.json must contain a 'segGroups' list.")

    frame_keys, aligned_c2w, intrinsics = _load_aligned_camera_data(pose_payload, np=np)
    source_to_canonical, alignment_report = _build_canonical_transform(aligned_c2w[0], np=np)
    canonical_vertices = _transform_points(vertices, source_to_canonical, np=np)
    camera_pose = _camera_world_to_camera(aligned_c2w, source_to_canonical, np=np)

    selected_classes_path = _resolve_instance_classes_path(
        scene_dir=scene_dir,
        explicit_path=instance_classes_path,
    )
    allowed_labels = None
    if label_policy == "official_instances":
        if selected_classes_path is None or not selected_classes_path.is_file():
            raise FileNotFoundError(
                "ScanNet++ official instance class list was not found. Pass "
                "--scannetpp_instance_classes or use --scannetpp_label_policy all."
            )
        allowed_labels = {
            line.strip().casefold()
            for line in selected_classes_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }

    accepted_groups, filtered_groups = _filter_annotation_groups(
        groups=groups,
        allowed_labels=allowed_labels,
        min_instance_vertices=min_instance_vertices,
    )
    group_vertex_indices, mapping_report = _map_groups_to_vertices(
        segment_indices=segment_indices,
        groups=accepted_groups,
        np=np,
    )
    objects, empty_groups = _build_object_records(
        groups=accepted_groups,
        group_vertex_indices=group_vertex_indices,
        canonical_vertices=canonical_vertices,
        np=np,
    )

    scene_id = scene_dir.name
    payload = {
        "coordinate_system": "scannetpp_gravity_first_view_forward",
        "source": {
            "dataset": "ScanNet++",
            "scene_id": scene_id,
            "scene_dir": str(scene_dir),
            "geometry": str(paths["mesh"]),
            "annotations": str(paths["annotations"]),
            "instance_identity": "segments_anno.segGroups.objectId",
            "geometry_backend": "scannetpp_ground_truth",
        },
        "objects": objects,
    }
    objects_output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    sample_indices = _uniform_sample_indices(
        canonical_vertices.shape[0],
        max_scene_points,
        np=np,
    )
    np.save(output_dir / "scene_points.npy", canonical_vertices[sample_indices].astype(np.float32))
    np.save(output_dir / "scene_colors.npy", colors[sample_indices].astype(np.uint8))
    np.save(output_dir / "camera_pose.npy", camera_pose.astype(np.float32))
    np.save(output_dir / "intrinsic.npy", intrinsics.astype(np.float32))
    np.save(output_dir / "frame_indices.npy", np.arange(len(frame_keys), dtype=np.int32))
    np.save(output_dir / "source_to_canonical.npy", source_to_canonical.astype(np.float64))

    metadata = {
        "version": SCANNETPP_IMPORT_VERSION,
        "scene_id": scene_id,
        "scene_dir": str(scene_dir),
        "geometry_backend": "scannetpp_ground_truth",
        "coordinate_system": payload["coordinate_system"],
        "coordinate_alignment": alignment_report,
        "label_policy": label_policy,
        "instance_classes_path": str(selected_classes_path) if selected_classes_path else None,
        "min_instance_vertices": min_instance_vertices,
        "max_scene_points": max_scene_points,
        "mesh": ply_metadata,
        "num_pose_frames": len(frame_keys),
        "num_annotation_groups": len(groups),
        "num_accepted_groups": len(accepted_groups),
        "num_objects": len(objects),
        "num_empty_groups": len(empty_groups),
        "filtered_groups": filtered_groups,
        "empty_groups": empty_groups,
        "segment_mapping": mapping_report,
        "scene_point_sample_count": int(len(sample_indices)),
        "source_files": {
            key: _path_signature(path)
            for key, path in paths.items()
        },
        "outputs": {
            "objects": str(objects_output_path),
            "scene_points": str(output_dir / "scene_points.npy"),
            "scene_colors": str(output_dir / "scene_colors.npy"),
            "camera_pose": str(output_dir / "camera_pose.npy"),
            "intrinsic": str(output_dir / "intrinsic.npy"),
        },
    }
    metadata_path = output_dir / "scannetpp_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {
        "payload": payload,
        "objects_path": objects_output_path,
        "metadata_path": metadata_path,
        "scene_points_path": output_dir / "scene_points.npy",
        "scene_colors_path": output_dir / "scene_colors.npy",
        "camera_pose_path": output_dir / "camera_pose.npy",
        "intrinsic_path": output_dir / "intrinsic.npy",
        "metadata": metadata,
    }


def _validate_scene(scene_dir: Path) -> dict[str, Path]:
    if not scene_dir.is_dir():
        raise FileNotFoundError(f"ScanNet++ scene directory does not exist: {scene_dir}")
    paths = {
        "video": scene_dir / "iphone/rgb.mkv",
        "poses": scene_dir / "iphone/pose_intrinsic_imu.json",
        "mesh": scene_dir / "scans/mesh_aligned_0.05.ply",
        "segments": scene_dir / "scans/segments.json",
        "annotations": scene_dir / "scans/segments_anno.json",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("ScanNet++ scene is incomplete; missing: " + ", ".join(missing))
    return paths


def _load_aligned_camera_data(payload: Any, np: Any) -> tuple[list[str], Any, Any]:
    if not isinstance(payload, dict) or not payload:
        raise ValueError("pose_intrinsic_imu.json must contain frame records.")
    frame_keys = sorted(payload, key=_frame_key_index)
    poses = []
    intrinsics = []
    for frame_key in frame_keys:
        record = payload[frame_key]
        if not isinstance(record, dict) or "aligned_pose" not in record or "intrinsic" not in record:
            raise ValueError(f"Missing aligned_pose/intrinsic for {frame_key}.")
        pose = np.asarray(record["aligned_pose"], dtype=np.float64)
        intrinsic = np.asarray(record["intrinsic"], dtype=np.float64)
        if pose.shape != (4, 4) or intrinsic.shape != (3, 3):
            raise ValueError(f"Invalid camera arrays for {frame_key}: {pose.shape}, {intrinsic.shape}")
        poses.append(pose)
        intrinsics.append(intrinsic)
    return frame_keys, np.stack(poses), np.stack(intrinsics)


def _build_canonical_transform(first_c2w: Any, np: Any) -> tuple[Any, dict[str, Any]]:
    """Build source-world to +X-right/+Y-down/+Z-forward coordinates."""

    origin = np.asarray(first_c2w[:3, 3], dtype=np.float64)
    source_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    down = -source_up
    camera_forward = np.asarray(first_c2w[:3, 2], dtype=np.float64)
    forward = camera_forward - source_up * float(np.dot(camera_forward, source_up))
    forward_norm = float(np.linalg.norm(forward))
    if forward_norm < 1e-8:
        camera_right = np.asarray(first_c2w[:3, 0], dtype=np.float64)
        camera_right -= source_up * float(np.dot(camera_right, source_up))
        right_norm = float(np.linalg.norm(camera_right))
        if right_norm < 1e-8:
            raise ValueError("First ScanNet++ camera has no stable horizontal orientation.")
        right = camera_right / right_norm
        forward = np.cross(right, down)
    else:
        forward /= forward_norm
        right = np.cross(down, forward)
        right /= np.linalg.norm(right)
        forward = np.cross(right, down)
        forward /= np.linalg.norm(forward)

    basis_canonical_to_source = np.column_stack([right, down, forward])
    source_to_canonical = np.eye(4, dtype=np.float64)
    source_to_canonical[:3, :3] = basis_canonical_to_source.T
    source_to_canonical[:3, 3] = -basis_canonical_to_source.T @ origin
    report = {
        "source_coordinate_system": "ScanNet++ aligned mesh (+Z up)",
        "target_coordinate_system": "+X right, +Y down, +Z first-view-forward",
        "origin_source": origin.tolist(),
        "first_camera_forward_source": camera_forward.tolist(),
        "horizontal_forward_source": forward.tolist(),
        "right_source": right.tolist(),
        "down_source": down.tolist(),
        "source_to_canonical": source_to_canonical.tolist(),
    }
    return source_to_canonical, report


def _camera_world_to_camera(aligned_c2w: Any, source_to_canonical: Any, np: Any) -> Any:
    canonical_c2w = np.einsum("ij,njk->nik", source_to_canonical, aligned_c2w)
    return np.linalg.inv(canonical_c2w)


def _transform_points(points: Any, transform: Any, np: Any) -> Any:
    return points @ transform[:3, :3].T + transform[:3, 3]


def _filter_annotation_groups(
    groups: list[Any],
    allowed_labels: set[str] | None,
    min_instance_vertices: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    accepted = []
    filtered = []
    for index, group in enumerate(groups):
        if not isinstance(group, dict):
            filtered.append({"index": index, "reason": "invalid_record"})
            continue
        label = str(group.get("label", "")).strip()
        segments = group.get("segments")
        reason = None
        if not label:
            reason = "empty_label"
        elif not isinstance(segments, list):
            reason = "invalid_segments"
        elif len(segments) < min_instance_vertices:
            reason = "too_few_annotated_segments"
        elif allowed_labels is not None and label.casefold() not in allowed_labels:
            reason = "not_in_official_instance_classes"
        if reason is not None:
            filtered.append(
                {
                    "annotation_id": group.get("id"),
                    "object_id": group.get("objectId"),
                    "label": label,
                    "reason": reason,
                    "num_segments": len(segments) if isinstance(segments, list) else None,
                }
            )
            continue
        accepted.append(group)
    return accepted, filtered


def _map_groups_to_vertices(
    segment_indices: Any,
    groups: list[dict[str, Any]],
    np: Any,
) -> tuple[list[Any], dict[str, Any]]:
    if not groups:
        return [], {"mapped_vertices": 0, "overlapping_segment_assignments": 0}
    minimum = int(segment_indices.min())
    maximum = int(segment_indices.max())
    if minimum < 0 or maximum > max(10_000_000, segment_indices.size * 4):
        raise ValueError(f"Unsupported sparse ScanNet++ segment ID range: {minimum}..{maximum}")

    segment_to_group = np.full(maximum + 1, -1, dtype=np.int32)
    overlaps = 0
    for group_index, group in enumerate(groups):
        ids = np.asarray(group["segments"], dtype=np.int64)
        ids = ids[(ids >= 0) & (ids <= maximum)]
        if ids.size == 0:
            continue
        overlaps += int(np.count_nonzero(segment_to_group[ids] >= 0))
        segment_to_group[ids] = group_index
    mapped_group = segment_to_group[segment_indices]
    vertex_indices = [np.flatnonzero(mapped_group == index) for index in range(len(groups))]
    return vertex_indices, {
        "mapped_vertices": int(np.count_nonzero(mapped_group >= 0)),
        "unmapped_vertices": int(np.count_nonzero(mapped_group < 0)),
        "overlapping_segment_assignments": overlaps,
        "segment_id_min": minimum,
        "segment_id_max": maximum,
    }


def _build_object_records(
    groups: list[dict[str, Any]],
    group_vertex_indices: list[Any],
    canonical_vertices: Any,
    np: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    objects = []
    empty = []
    used_track_ids: set[int] = set()
    for group_index, (group, vertex_indices) in enumerate(zip(groups, group_vertex_indices)):
        points = canonical_vertices[vertex_indices]
        points = points[np.isfinite(points).all(axis=1)]
        if points.size == 0:
            empty.append({"annotation_id": group.get("id"), "label": group.get("label")})
            continue
        minimum = points.min(axis=0)
        maximum = points.max(axis=0)
        center = (minimum + maximum) * 0.5
        size = maximum - minimum
        raw_track_id = group.get("objectId", group.get("id", group_index))
        try:
            track_id = int(raw_track_id)
        except (TypeError, ValueError):
            track_id = int(group.get("id", group_index))
        if track_id in used_track_ids:
            track_id = int(group.get("id", group_index))
        while track_id in used_track_ids:
            track_id += 1
        used_track_ids.add(track_id)
        vertex_count = int(points.shape[0])
        objects.append(
            {
                "track_id": track_id,
                "annotation_id": group.get("id"),
                "object_id": group.get("objectId"),
                "label": str(group.get("label", "")).strip(),
                "center_3d": center.tolist(),
                "center_method": "annotated_mesh_aabb_center",
                "bbox_3d": {
                    "aabb": {
                        "type": "scannetpp_annotated_mesh_axis_aligned",
                        "min": minimum.tolist(),
                        "max": maximum.tolist(),
                        "center": center.tolist(),
                        "size": size.tolist(),
                        "num_points_used": vertex_count,
                        "source_num_points": vertex_count,
                    }
                },
                "num_frames_used": 0,
                "num_points_used": vertex_count,
                "mean_score": 1.0,
                "median_point_conf": 1.0,
                "confidence": 1.0,
                "source": "scannetpp_mesh_instance_annotation",
            }
        )
    objects.sort(key=lambda item: int(item["track_id"]))
    return objects, empty


def _read_binary_ply_vertices(path: Path, np: Any) -> tuple[Any, Any, dict[str, Any]]:
    with path.open("rb") as file:
        first = file.readline().decode("ascii").strip()
        if first != "ply":
            raise ValueError(f"Not a PLY file: {path}")
        ply_format = None
        vertex_count = None
        current_element = None
        vertex_properties: list[tuple[str, str]] = []
        while True:
            raw_line = file.readline()
            if not raw_line:
                raise ValueError(f"PLY header has no end_header: {path}")
            line = raw_line.decode("ascii").strip()
            parts = line.split()
            if not parts or parts[0] in {"comment", "obj_info"}:
                continue
            if parts[0] == "format":
                ply_format = parts[1]
            elif parts[0] == "element":
                current_element = parts[1]
                if current_element == "vertex":
                    vertex_count = int(parts[2])
            elif parts[0] == "property" and current_element == "vertex":
                if parts[1] == "list":
                    raise ValueError("List-valued vertex properties are unsupported.")
                if parts[1] not in PLY_SCALAR_DTYPES:
                    raise ValueError(f"Unsupported PLY property type: {parts[1]}")
                vertex_properties.append((parts[2], PLY_SCALAR_DTYPES[parts[1]]))
            elif parts[0] == "end_header":
                data_offset = file.tell()
                break
        if ply_format != "binary_little_endian" or vertex_count is None:
            raise ValueError("ScanNet++ importer requires a binary_little_endian PLY with vertices.")
        dtype = np.dtype(vertex_properties, align=False)
        file.seek(data_offset)
        records = np.fromfile(file, dtype=dtype, count=vertex_count)
    if records.shape[0] != vertex_count:
        raise ValueError(f"PLY vertex data is truncated: {records.shape[0]} vs {vertex_count}")
    required = {"x", "y", "z"}
    if not required.issubset(records.dtype.names or ()):
        raise ValueError("PLY vertex properties must include x, y, and z.")
    vertices = np.column_stack([records["x"], records["y"], records["z"]]).astype(np.float64)
    if {"red", "green", "blue"}.issubset(records.dtype.names or ()):
        colors = np.column_stack([records["red"], records["green"], records["blue"]]).astype(np.uint8)
    else:
        colors = np.full((vertex_count, 3), 180, dtype=np.uint8)
    return vertices, colors, {
        "path": str(path),
        "format": ply_format,
        "num_vertices": vertex_count,
        "vertex_record_bytes": int(dtype.itemsize),
        "properties": [name for name, _ in vertex_properties],
    }


def _resolve_instance_classes_path(scene_dir: Path, explicit_path: str | Path | None) -> Path | None:
    if explicit_path is not None:
        return Path(explicit_path).resolve()
    candidate = scene_dir.parent.parent / "metadata/instance_classes.txt"
    return candidate.resolve() if candidate.is_file() else None


def _uniform_sample_indices(count: int, limit: int, np: Any) -> Any:
    if count <= limit:
        return np.arange(count, dtype=np.int64)
    return np.linspace(0, count - 1, num=limit, dtype=np.int64)


def _frame_key_index(value: str) -> int:
    try:
        return int(str(value).rsplit("_", 1)[-1])
    except ValueError as exc:
        raise ValueError(f"Invalid ScanNet++ frame key: {value}") from exc


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _path_signature(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _load_numpy() -> Any:
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError("ScanNet++ import requires numpy.") from exc
    return np
