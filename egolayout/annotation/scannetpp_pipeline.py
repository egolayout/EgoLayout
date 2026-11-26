"""Independent ScanNet++ annotation-backed pipeline branch."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any

from .orientation_estimator import (
    DEFAULT_ORIENT_ANYTHING_MODEL,
    DEFAULT_ORIENT_ANYTHING_REPO,
    run_orientation_estimation,
)
from .scannetpp_orientation import prepare_scannetpp_orientation_inputs
from .scannetpp_wrapper import SCANNETPP_IMPORT_VERSION, run_scannetpp


LOGGER = logging.getLogger(__name__)


def run_scannetpp_pipeline(args: Any) -> dict[str, Any]:
    """Import official mesh instances and estimate their headings."""

    output_dir = args.output_dir.resolve()
    scannetpp_dir = output_dir / "scannetpp"
    objects_json = output_dir / "objects.json"
    objects_oriented_json = output_dir / "objects_oriented.json"
    orientation_dir = output_dir / "scannetpp_orientation"
    output_dir.mkdir(parents=True, exist_ok=True)
    result = _load_reusable_import(args, scannetpp_dir, objects_json)
    if result is None:
        LOGGER.info("ScanNet++ Stage 1/2: importing aligned mesh and instance annotations")
        result = run_scannetpp(
            scene_dir=args.scannetpp_scene_dir,
            output_dir=scannetpp_dir,
            objects_output_path=objects_json,
            instance_classes_path=args.scannetpp_instance_classes,
            label_policy=args.scannetpp_label_policy,
            min_instance_vertices=args.scannetpp_min_instance_vertices,
            max_scene_points=200_000,
        )
    else:
        LOGGER.info("ScanNet++ Stage 1/2: reusing validated ground-truth import")

    LOGGER.info("ScanNet++ Stage 2/2: rendering annotated instance masks for orientation")
    orientation_inputs = prepare_scannetpp_orientation_inputs(
        scene_dir=args.scannetpp_scene_dir,
        import_dir=scannetpp_dir,
        objects_json_path=objects_json,
        output_dir=orientation_dir,
        candidate_frame_count=args.scannetpp_orientation_candidate_frames,
        render_width=args.scannetpp_orientation_render_width,
        max_views_per_object=1,
        min_mask_area=args.scannetpp_orientation_min_mask_area,
    )
    LOGGER.info("ScanNet++ Stage 2/2: estimating 3D object orientations")
    payload = run_orientation_estimation(
        objects_json_path=objects_json,
        tracks_json_path=orientation_inputs["tracks_path"],
        frame_dir=orientation_inputs["frame_dir"],
        mask_base_dir=orientation_inputs["mask_base_dir"],
        camera_pose_path=scannetpp_dir / "camera_pose.npy",
        output_path=objects_oriented_json,
        debug_output_path=orientation_dir / "orientation_debug.json",
        crop_output_dir=orientation_dir / "crops",
        cache_output_dir=orientation_dir / "cache",
        backend="orient_anything",
        repo_path=args.orient_anything_repo or DEFAULT_ORIENT_ANYTHING_REPO,
        model_path=args.orient_anything_model or DEFAULT_ORIENT_ANYTHING_MODEL,
        max_frames_per_object=1,
        crop_padding=0.25,
        front_axis="+x",
    )
    shutil.copy2(result["metadata_path"], output_dir / "scannetpp_metadata.json")
    LOGGER.info("Wrote %s (%d objects)", objects_oriented_json, len(payload["objects"]))
    return payload


def _load_reusable_import(args: Any, scannetpp_dir: Path, objects_json: Path) -> dict[str, Any] | None:
    metadata_path = scannetpp_dir / "scannetpp_metadata.json"
    metadata = _load_json(metadata_path)
    payload = _load_json(objects_json)
    if not isinstance(metadata, dict) or not isinstance(payload, dict):
        return None
    if (
        metadata.get("version") != SCANNETPP_IMPORT_VERSION
        or metadata.get("scene_dir") != str(args.scannetpp_scene_dir.resolve())
        or metadata.get("label_policy") != args.scannetpp_label_policy
        or metadata.get("min_instance_vertices") != args.scannetpp_min_instance_vertices
        or metadata.get("max_scene_points") != 200_000
        or not isinstance(payload.get("objects"), list)
    ):
        return None
    source_files = metadata.get("source_files")
    if not isinstance(source_files, dict):
        return None
    for signature in source_files.values():
        if not isinstance(signature, dict):
            return None
        path = Path(str(signature.get("path", "")))
        if not path.is_file():
            return None
        stat = path.stat()
        if stat.st_size != signature.get("size") or stat.st_mtime_ns != signature.get("mtime_ns"):
            return None
    required = {
        "scene_points_path": scannetpp_dir / "scene_points.npy",
        "scene_colors_path": scannetpp_dir / "scene_colors.npy",
        "camera_pose_path": scannetpp_dir / "camera_pose.npy",
        "intrinsic_path": scannetpp_dir / "intrinsic.npy",
    }
    if not all(path.is_file() for path in required.values()):
        return None
    return {
        "payload": payload,
        "objects_path": objects_json,
        "metadata_path": metadata_path,
        "metadata": metadata,
        **required,
    }


def _load_json(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
