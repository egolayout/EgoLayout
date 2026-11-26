"""Prepare ScanNet++ annotated mesh instances for OrientAnything Stage 5."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .scannetpp_wrapper import _load_json, _read_binary_ply_vertices, _transform_points


SCANNETPP_ORIENTATION_INPUT_VERSION = 1


def prepare_scannetpp_orientation_inputs(
    scene_dir: str | Path,
    import_dir: str | Path,
    objects_json_path: str | Path,
    output_dir: str | Path,
    candidate_frame_count: int = 64,
    render_width: int = 960,
    max_views_per_object: int = 1,
    min_mask_area: int = 400,
) -> dict[str, Path]:
    """Render annotated instance triangles into selected iPhone RGB views."""

    np, cv2 = _load_dependencies()
    scene_dir = Path(scene_dir).resolve()
    import_dir = Path(import_dir).resolve()
    objects_json_path = Path(objects_json_path).resolve()
    output_dir = Path(output_dir).resolve()
    if candidate_frame_count < 1 or render_width < 64 or max_views_per_object < 1:
        raise ValueError("Invalid ScanNet++ orientation rendering parameters.")
    if min_mask_area < 1:
        raise ValueError("min_mask_area must be at least 1.")

    metadata_path = output_dir / "orientation_inputs_metadata.json"
    tracks_path = output_dir / "tracks.json"
    reusable = _load_reusable_inputs(
        metadata_path=metadata_path,
        tracks_path=tracks_path,
        source_paths={
            "mesh": scene_dir / "scans/mesh_aligned_0.05.ply",
            "segments": scene_dir / "scans/segments.json",
            "annotations": scene_dir / "scans/segments_anno.json",
            "video": scene_dir / "iphone/rgb.mkv",
            "objects": objects_json_path,
            "camera_pose": import_dir / "camera_pose.npy",
            "intrinsic": import_dir / "intrinsic.npy",
            "transform": import_dir / "source_to_canonical.npy",
        },
        parameters={
            "candidate_frame_count": candidate_frame_count,
            "render_width": render_width,
            "max_views_per_object": max_views_per_object,
            "min_mask_area": min_mask_area,
        },
    )
    if reusable:
        return {
            "tracks_path": tracks_path,
            "frame_dir": output_dir / "frames",
            "mask_base_dir": output_dir,
            "metadata_path": metadata_path,
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = output_dir / "frames"
    masks_dir = output_dir / "masks"
    frames_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    mesh_path = scene_dir / "scans/mesh_aligned_0.05.ply"
    vertices, _colors, _ply_metadata = _read_binary_ply_vertices(mesh_path, np=np)
    faces = _read_binary_ply_triangles(mesh_path, np=np)
    source_to_canonical = np.load(import_dir / "source_to_canonical.npy")
    vertices = _transform_points(vertices, source_to_canonical, np=np)
    camera_pose = np.load(import_dir / "camera_pose.npy").astype(np.float64)
    intrinsics = np.load(import_dir / "intrinsic.npy").astype(np.float64)
    objects_payload = _load_json(objects_json_path)
    objects = objects_payload.get("objects", [])
    if not isinstance(objects, list):
        raise ValueError("objects.json must contain an objects list.")

    segment_indices = np.asarray(
        _load_json(scene_dir / "scans/segments.json").get("segIndices"),
        dtype=np.int64,
    )
    annotations = _load_json(scene_dir / "scans/segments_anno.json").get("segGroups")
    if segment_indices.shape != (vertices.shape[0],) or not isinstance(annotations, list):
        raise ValueError("Invalid ScanNet++ segment annotations.")
    groups_by_id = {str(group.get("id")): group for group in annotations if isinstance(group, dict)}
    vertex_track_ids = _build_vertex_track_ids(
        segment_indices=segment_indices,
        objects=objects,
        groups_by_id=groups_by_id,
        np=np,
    )
    faces_by_track = _group_faces_by_track(faces=faces, vertex_track_ids=vertex_track_ids, np=np)

    first_frame = _read_video_frame(scene_dir / "iphone/rgb.mkv", 0, cv2=cv2)
    source_height, source_width = first_frame.shape[:2]
    render_height = int(round(render_width * source_height / source_width))
    candidate_indices = np.unique(
        np.linspace(0, camera_pose.shape[0] - 1, candidate_frame_count, dtype=np.int64)
    )
    selected_by_track: dict[int, list[int]] = {}
    selection_debug: list[dict[str, Any]] = []
    for obj in objects:
        track_id = int(obj["track_id"])
        selected, candidates = _select_object_views(
            obj=obj,
            candidate_indices=candidate_indices,
            camera_pose=camera_pose,
            intrinsics=intrinsics,
            source_size=(source_width, source_height),
            render_size=(render_width, render_height),
            max_views=max_views_per_object,
            np=np,
        )
        selected_by_track[track_id] = selected
        selection_debug.append(
            {
                "track_id": track_id,
                "label": str(obj.get("label", "")),
                "selected_frames": selected,
                "top_candidates": candidates[:5],
                "num_instance_faces": int(faces_by_track.get(track_id, np.empty((0, 3))).shape[0]),
            }
        )

    selected_frame_indices = sorted({idx for values in selected_by_track.values() for idx in values})
    _extract_video_frames(
        video_path=scene_dir / "iphone/rgb.mkv",
        frame_indices=selected_frame_indices,
        output_dir=frames_dir,
        output_size=(render_width, render_height),
        cv2=cv2,
    )

    tracks = []
    rendered_count = 0
    for obj in objects:
        track_id = int(obj["track_id"])
        object_faces = faces_by_track.get(track_id)
        frame_records = []
        if object_faces is not None and object_faces.size:
            for frame_index in selected_by_track.get(track_id, []):
                mask = _render_object_mask(
                    vertices=vertices,
                    faces=object_faces,
                    camera_pose=camera_pose[frame_index],
                    intrinsic=intrinsics[frame_index],
                    source_size=(source_width, source_height),
                    output_size=(render_width, render_height),
                    np=np,
                    cv2=cv2,
                )
                mask_area = int(np.count_nonzero(mask))
                if mask_area < min_mask_area:
                    continue
                mask_name = f"frame_{frame_index:06d}_track_{track_id}.png"
                mask_path = masks_dir / mask_name
                if not cv2.imwrite(str(mask_path), mask):
                    raise OSError(f"Failed to write ScanNet++ instance mask: {mask_path}")
                frame_records.append(
                    {
                        "frame_index": int(frame_index),
                        "mask_path": f"masks/{mask_name}",
                        "score": 1.0,
                        "mask_area": mask_area,
                    }
                )
                rendered_count += 1
        tracks.append(
            {
                "track_id": track_id,
                "label": str(obj.get("label", "")),
                "frames": frame_records,
                "source": "scannetpp_annotated_mesh_projection",
            }
        )

    tracks_payload = {
        "source": "scannetpp_annotated_mesh_projection",
        "tracks": tracks,
    }
    tracks_path.write_text(json.dumps(tracks_payload, indent=2), encoding="utf-8")
    source_paths = {
        "mesh": mesh_path,
        "segments": scene_dir / "scans/segments.json",
        "annotations": scene_dir / "scans/segments_anno.json",
        "video": scene_dir / "iphone/rgb.mkv",
        "objects": objects_json_path,
        "camera_pose": import_dir / "camera_pose.npy",
        "intrinsic": import_dir / "intrinsic.npy",
        "transform": import_dir / "source_to_canonical.npy",
    }
    metadata = {
        "version": SCANNETPP_ORIENTATION_INPUT_VERSION,
        "parameters": {
            "candidate_frame_count": candidate_frame_count,
            "render_width": render_width,
            "max_views_per_object": max_views_per_object,
            "min_mask_area": min_mask_area,
        },
        "source_files": {name: _path_signature(path) for name, path in source_paths.items()},
        "source_video_size": [source_width, source_height],
        "render_size": [render_width, render_height],
        "candidate_frames": candidate_indices.tolist(),
        "extracted_frames": selected_frame_indices,
        "num_tracks": len(tracks),
        "num_tracks_with_masks": sum(bool(track["frames"]) for track in tracks),
        "num_rendered_masks": rendered_count,
        "selection": selection_debug,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {
        "tracks_path": tracks_path,
        "frame_dir": frames_dir,
        "mask_base_dir": output_dir,
        "metadata_path": metadata_path,
    }


def _read_binary_ply_triangles(path: Path, np: Any) -> Any:
    with path.open("rb") as file:
        vertex_count = None
        face_count = None
        vertex_properties: list[str] = []
        current_element = None
        while True:
            raw = file.readline()
            if not raw:
                raise ValueError(f"PLY header has no end_header: {path}")
            line = raw.decode("ascii").strip()
            parts = line.split()
            if parts[:2] == ["format", "binary_little_endian"]:
                pass
            elif parts[:1] == ["element"]:
                current_element = parts[1]
                if current_element == "vertex":
                    vertex_count = int(parts[2])
                elif current_element == "face":
                    face_count = int(parts[2])
            elif parts[:1] == ["property"] and current_element == "vertex":
                if parts[1] == "list":
                    raise ValueError("List-valued PLY vertex properties are unsupported.")
                vertex_properties.append(parts[1])
            elif line == "end_header":
                data_offset = file.tell()
                break
        if vertex_count is None or face_count is None:
            raise ValueError("PLY must contain vertex and face elements.")
        scalar_bytes = {
            "char": 1, "uchar": 1, "int8": 1, "uint8": 1,
            "short": 2, "ushort": 2, "int16": 2, "uint16": 2,
            "int": 4, "uint": 4, "int32": 4, "uint32": 4,
            "float": 4, "float32": 4, "double": 8, "float64": 8,
        }
        try:
            vertex_stride = sum(scalar_bytes[name] for name in vertex_properties)
        except KeyError as exc:
            raise ValueError(f"Unsupported PLY vertex type: {exc.args[0]}") from exc
        file.seek(data_offset + vertex_count * vertex_stride)
        dtype = np.dtype([("count", "u1"), ("indices", "<i4", (3,))])
        records = np.fromfile(file, dtype=dtype, count=face_count)
    if records.shape[0] != face_count or not np.all(records["count"] == 3):
        raise ValueError("ScanNet++ orientation renderer requires a triangle-only PLY.")
    return records["indices"].astype(np.int32, copy=True)


def _build_vertex_track_ids(
    segment_indices: Any,
    objects: list[dict[str, Any]],
    groups_by_id: dict[str, dict[str, Any]],
    np: Any,
) -> Any:
    maximum = int(segment_indices.max())
    segment_tracks = np.full(maximum + 1, -1, dtype=np.int32)
    for obj in objects:
        group = groups_by_id.get(str(obj.get("annotation_id")))
        if group is None:
            continue
        ids = np.asarray(group.get("segments", []), dtype=np.int64)
        ids = ids[(ids >= 0) & (ids <= maximum)]
        segment_tracks[ids] = int(obj["track_id"])
    return segment_tracks[segment_indices]


def _group_faces_by_track(faces: Any, vertex_track_ids: Any, np: Any) -> dict[int, Any]:
    first = vertex_track_ids[faces[:, 0]]
    second = vertex_track_ids[faces[:, 1]]
    third = vertex_track_ids[faces[:, 2]]
    valid = (first >= 0) & (first == second) & (first == third)
    valid_faces = faces[valid]
    track_ids = first[valid]
    order = np.argsort(track_ids, kind="stable")
    valid_faces = valid_faces[order]
    track_ids = track_ids[order]
    unique, starts = np.unique(track_ids, return_index=True)
    ends = np.r_[starts[1:], len(track_ids)]
    return {
        int(track_id): valid_faces[start:end]
        for track_id, start, end in zip(unique, starts, ends)
    }


def _select_object_views(
    obj: dict[str, Any],
    candidate_indices: Any,
    camera_pose: Any,
    intrinsics: Any,
    source_size: tuple[int, int],
    render_size: tuple[int, int],
    max_views: int,
    np: Any,
) -> tuple[list[int], list[dict[str, Any]]]:
    aabb = obj["bbox_3d"]["aabb"]
    minimum = np.asarray(aabb["min"], dtype=np.float64)
    maximum = np.asarray(aabb["max"], dtype=np.float64)
    corners = np.asarray(
        [[x, y, z] for x in (minimum[0], maximum[0]) for y in (minimum[1], maximum[1]) for z in (minimum[2], maximum[2])],
        dtype=np.float64,
    )
    center = (minimum + maximum) * 0.5
    candidates = []
    for frame_index in candidate_indices:
        pose = camera_pose[int(frame_index)]
        center_camera = pose[:3, :3] @ center + pose[:3, 3]
        camera_points = corners @ pose[:3, :3].T + pose[:3, 3]
        if center_camera[2] <= 0.05 or np.count_nonzero(camera_points[:, 2] > 0.05) < 4:
            continue
        projected = _project_points(
            camera_points[camera_points[:, 2] > 0.05],
            intrinsics[int(frame_index)],
            source_size=source_size,
            output_size=render_size,
            np=np,
        )
        width, height = render_size
        x0 = max(0.0, float(projected[:, 0].min()))
        x1 = min(float(width), float(projected[:, 0].max()))
        y0 = max(0.0, float(projected[:, 1].min()))
        y1 = min(float(height), float(projected[:, 1].max()))
        area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
        if area < 256.0:
            continue
        center_uv = _project_points(
            center_camera[None],
            intrinsics[int(frame_index)],
            source_size=source_size,
            output_size=render_size,
            np=np,
        )[0]
        center_offset = ((center_uv[0] - width * 0.5) / width) ** 2 + ((center_uv[1] - height * 0.5) / height) ** 2
        score = area / (1.0 + 2.0 * center_offset)
        candidates.append(
            {
                "frame_index": int(frame_index),
                "score": float(score),
                "projected_area": float(area),
                "camera_depth": float(center_camera[2]),
            }
        )
    candidates.sort(key=lambda item: (-item["score"], item["frame_index"]))
    selected = [int(item["frame_index"]) for item in candidates[:max_views]]
    return selected, candidates


def _render_object_mask(
    vertices: Any,
    faces: Any,
    camera_pose: Any,
    intrinsic: Any,
    source_size: tuple[int, int],
    output_size: tuple[int, int],
    np: Any,
    cv2: Any,
) -> Any:
    triangles = vertices[faces]
    camera_triangles = triangles @ camera_pose[:3, :3].T + camera_pose[:3, 3]
    camera_triangles = camera_triangles[np.all(camera_triangles[:, :, 2] > 0.05, axis=1)]
    width, height = output_size
    mask = np.zeros((height, width), dtype=np.uint8)
    if camera_triangles.size == 0:
        return mask
    projected = _project_points(
        camera_triangles.reshape(-1, 3),
        intrinsic,
        source_size=source_size,
        output_size=output_size,
        np=np,
    ).reshape(-1, 3, 2)
    x_min = projected[:, :, 0].min(axis=1)
    x_max = projected[:, :, 0].max(axis=1)
    y_min = projected[:, :, 1].min(axis=1)
    y_max = projected[:, :, 1].max(axis=1)
    visible = (x_max >= 0) & (x_min < width) & (y_max >= 0) & (y_min < height)
    projected = projected[visible]
    if projected.size == 0:
        return mask
    projected[:, :, 0] = np.clip(projected[:, :, 0], -width, width * 2)
    projected[:, :, 1] = np.clip(projected[:, :, 1], -height, height * 2)
    polygons = np.rint(projected).astype(np.int32)
    cv2.fillPoly(mask, polygons, 255)
    return mask


def _project_points(
    points_camera: Any,
    intrinsic: Any,
    source_size: tuple[int, int],
    output_size: tuple[int, int],
    np: Any,
) -> Any:
    source_width, source_height = source_size
    output_width, output_height = output_size
    scale_x = output_width / source_width
    scale_y = output_height / source_height
    z = points_camera[:, 2]
    u = (intrinsic[0, 0] * points_camera[:, 0] / z + intrinsic[0, 2]) * scale_x
    v = (intrinsic[1, 1] * points_camera[:, 1] / z + intrinsic[1, 2]) * scale_y
    return np.column_stack([u, v])


def _extract_video_frames(
    video_path: Path,
    frame_indices: list[int],
    output_dir: Path,
    output_size: tuple[int, int],
    cv2: Any,
) -> None:
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise OSError(f"Failed to open ScanNet++ video: {video_path}")
        for frame_index in frame_indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            success, frame = capture.read()
            if not success:
                raise OSError(f"Failed to decode ScanNet++ frame {frame_index}: {video_path}")
            frame = cv2.resize(frame, output_size, interpolation=cv2.INTER_AREA)
            path = output_dir / f"frame_{frame_index:06d}.jpg"
            if not cv2.imwrite(str(path), frame):
                raise OSError(f"Failed to write ScanNet++ frame: {path}")
    finally:
        capture.release()


def _read_video_frame(video_path: Path, frame_index: int, cv2: Any) -> Any:
    capture = cv2.VideoCapture(str(video_path))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        success, frame = capture.read()
        if not success:
            raise OSError(f"Failed to decode ScanNet++ frame {frame_index}: {video_path}")
        return frame
    finally:
        capture.release()


def _load_reusable_inputs(
    metadata_path: Path,
    tracks_path: Path,
    source_paths: dict[str, Path],
    parameters: dict[str, Any],
) -> bool:
    if not metadata_path.is_file() or not tracks_path.is_file():
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        tracks = json.loads(tracks_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if (
        metadata.get("version") != SCANNETPP_ORIENTATION_INPUT_VERSION
        or metadata.get("parameters") != parameters
        or metadata.get("source_files") != {name: _path_signature(path) for name, path in source_paths.items()}
        or not isinstance(tracks.get("tracks"), list)
    ):
        return False
    for track in tracks["tracks"]:
        for frame in track.get("frames", []):
            if not (metadata_path.parent / frame["mask_path"]).is_file():
                return False
            if not (metadata_path.parent / "frames" / f"frame_{int(frame['frame_index']):06d}.jpg").is_file():
                return False
    return True


def _path_signature(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _load_dependencies() -> tuple[Any, Any]:
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise ImportError("ScanNet++ orientation rendering requires numpy and opencv-python.") from exc
    return np, cv2
