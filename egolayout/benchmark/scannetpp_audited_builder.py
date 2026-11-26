"""Build a manually audited ScanNet++ evaluation dataset."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import shutil
from typing import Any


LOGGER = logging.getLogger(__name__)
CAMERA_CONVENTION = "opencv_c2w_x_right_y_down_z_forward"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument(
        "--candidate-root",
        type=Path,
        required=True,
    )
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    payload = build_audited_dataset(
        audit_root=args.audit_root,
        source_root=args.source_root,
        candidate_root=args.candidate_root,
        output_root=args.output_root,
    )
    print(json.dumps(payload["counts"], indent=2, ensure_ascii=False))


def build_audited_dataset(
    *,
    audit_root: Path,
    source_root: Path,
    candidate_root: Path,
    output_root: Path,
) -> dict[str, Any]:
    audit_root = audit_root.resolve()
    source_root = source_root.resolve()
    candidate_root = candidate_root.resolve()
    output_root = output_root.resolve()
    for path, label in (
        (audit_root, "audit root"),
        (source_root, "source pipeline root"),
        (candidate_root, "candidate image root"),
    ):
        if not path.is_dir():
            raise FileNotFoundError(f"Missing {label}: {path}")

    audit_files = sorted(audit_root.glob("*.json"))
    if not audit_files:
        raise FileNotFoundError(f"No audit JSON files found in {audit_root}")
    selected, unusable, pending, audit_file_metadata = _load_audits(audit_files)
    if pending:
        raise ValueError(
            f"Audit still contains {len(pending)} pending scenes: {pending[:10]}"
        )

    output_scenes = output_root / "pipeline_processed"
    staging_root = output_root / ".staging"
    output_root.mkdir(parents=True, exist_ok=True)
    output_scenes.mkdir(parents=True, exist_ok=True)
    staging_root.mkdir(parents=True, exist_ok=True)
    lock_path = output_root / ".build.lock"

    with lock_path.open("w", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                f"Another audited dataset build is using {output_root}"
            ) from error

        selected_ids = sorted(selected)
        unexpected = sorted(
            path.name
            for path in output_scenes.iterdir()
            if path.is_dir() and path.name not in selected
        )
        if unexpected:
            raise ValueError(
                "Output root contains scenes no longer selected; move or remove "
                f"them before rebuilding: {unexpected[:10]}"
            )

        reused = 0
        built = 0
        for index, scene_id in enumerate(selected_ids, start=1):
            record = selected[scene_id]
            record_hash = _json_sha256(record)
            target_scene = output_scenes / scene_id
            if _scene_is_complete(target_scene, record_hash):
                reused += 1
            else:
                _build_scene(
                    scene_id=scene_id,
                    record=record,
                    record_hash=record_hash,
                    source_root=source_root,
                    candidate_root=candidate_root,
                    output_scenes=output_scenes,
                    staging_root=staging_root,
                )
                built += 1
            if index == 1 or index % 25 == 0 or index == len(selected_ids):
                LOGGER.info(
                    "Audited ScanNet++ progress: %d/%d built=%d reused=%d",
                    index,
                    len(selected_ids),
                    built,
                    reused,
                )

        manifest = {
            "version": 1,
            "created_at": _utc_now(),
            "source_root": str(source_root),
            "candidate_root": str(candidate_root),
            "audit_root": str(audit_root),
            "output_root": str(output_scenes),
            "rule": (
                "retain scenes marked selected; View1 is fixed iPhone frame 0 "
                "and 1-2 additional views are manually selected"
            ),
            "counts": {
                "audited": len(selected) + len(unusable),
                "selected": len(selected),
                "unusable": len(unusable),
                "pending": len(pending),
                "built_this_run": built,
                "reused_this_run": reused,
                "final": len(selected),
            },
            "audit_files": audit_file_metadata,
            "final_scene_ids": selected_ids,
            "unusable_scene_ids": sorted(unusable),
        }
        _atomic_json(output_root / "audit_manifest.json", manifest)
        _validate_output(output_scenes, selected_ids)
        return manifest


def _load_audits(
    paths: list[Path],
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    list[dict[str, Any]],
]:
    selected: dict[str, dict[str, Any]] = {}
    unusable: dict[str, dict[str, Any]] = {}
    pending: dict[str, dict[str, Any]] = {}
    file_metadata: list[dict[str, Any]] = []
    seen: set[str] = set()

    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        scenes = payload.get("scenes")
        if not isinstance(scenes, list):
            raise ValueError(f"Audit file has no scenes array: {path}")
        counts = {"selected": 0, "unusable": 0, "pending": 0}
        for record in scenes:
            if not isinstance(record, dict):
                raise ValueError(f"Invalid scene record in {path}")
            scene_id = str(record.get("scene_id", "")).strip()
            if not scene_id or Path(scene_id).name != scene_id or scene_id in {".", ".."}:
                raise ValueError(f"Invalid audited scene_id in {path}")
            if scene_id in seen:
                raise ValueError(f"Duplicate audited scene: {scene_id}")
            seen.add(scene_id)
            status = str(record.get("status", "pending"))
            if status == "selected":
                _validate_selected_record(record, path)
                selected[scene_id] = record
            elif status == "unusable":
                unusable[scene_id] = record
            elif status == "pending":
                pending[scene_id] = record
            else:
                raise ValueError(
                    f"Unsupported audit status {status!r} for {scene_id}"
                )
            counts[status] += 1
        file_metadata.append(
            {
                "path": str(path),
                "sha256": _sha256(path),
                "package_id": payload.get("package_id"),
                "exported_at": payload.get("exported_at"),
                "counts": counts,
            }
        )
    return selected, unusable, pending, file_metadata


def _validate_selected_record(record: dict[str, Any], audit_path: Path) -> None:
    scene_id = str(record["scene_id"])
    view1 = record.get("view1")
    candidates = record.get("selected_candidates")
    selected_ids = record.get("selected_candidate_ids")
    if not isinstance(view1, dict) or int(view1.get("frame_index", -1)) != 0:
        raise ValueError(f"Selected scene has invalid View1: {scene_id}")
    if not isinstance(candidates, list) or len(candidates) not in {1, 2}:
        raise ValueError(
            f"Selected scene must have 1-2 candidates: {scene_id} in {audit_path}"
        )
    if not isinstance(selected_ids, list) or len(selected_ids) != len(candidates):
        raise ValueError(f"Candidate ID count mismatch for {scene_id}")
    actual_ids = [str(item.get("candidate_id", "")) for item in candidates]
    if actual_ids != [str(value) for value in selected_ids]:
        raise ValueError(f"Candidate order or IDs mismatch for {scene_id}")
    for item in [view1, *candidates]:
        _camera_item(item, scene_id=scene_id)


def _build_scene(
    *,
    scene_id: str,
    record: dict[str, Any],
    record_hash: str,
    source_root: Path,
    candidate_root: Path,
    output_scenes: Path,
    staging_root: Path,
) -> None:
    source_scene = source_root / scene_id
    source_candidates = candidate_root / scene_id
    if not source_scene.is_dir():
        raise FileNotFoundError(f"Missing source scene: {source_scene}")
    if not source_candidates.is_dir():
        raise FileNotFoundError(
            f"Missing candidate images for selected scene: {source_candidates}"
        )

    stage = staging_root / scene_id
    target = output_scenes / scene_id
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    for name in ("objects.json", "objects_oriented.json", "scannetpp_metadata.json", "scene_description.md"):
        original = source_scene / name
        if original.is_file():
            shutil.copy2(original, stage / name)
    if not (stage / "objects_oriented.json").is_file():
        raise FileNotFoundError(f"Missing oriented object annotations: {source_scene}")

    multiview = stage / "multiview_images"
    if multiview.exists():
        shutil.rmtree(multiview)
    multiview.mkdir(parents=True)

    camera_items = [record["view1"], *record["selected_candidates"]]
    selected_images: list[dict[str, Any]] = []
    retained_images: list[str] = []
    for order, item in enumerate(camera_items):
        camera = _camera_item(item, scene_id=scene_id)
        frame_index = camera["frame_index"]
        source_name = _safe_filename(
            item.get("source_file") or item.get("output_file")
        )
        source_image = source_candidates / source_name
        if not source_image.is_file() or source_image.stat().st_size == 0:
            raise FileNotFoundError(f"Missing candidate image: {source_image}")
        suffix = source_image.suffix.lower()
        output_name = f"view_{order:02d}_frame_{frame_index:06d}{suffix}"
        shutil.copy2(source_image, multiview / output_name)
        retained_images.append(f"multiview_images/{output_name}")
        selected_images.append(
            _selection_image(
                order=order,
                item=item,
                camera=camera,
                output_name=output_name,
            )
        )

    selection = {
        "version": 3,
        "status": "complete",
        "scene_id": scene_id,
        "completed_at": _utc_now(),
        "source": "ScanNet++ iPhone RGB",
        "image_asset": "iphone_video_path",
        "pose_asset": "iphone_pose_intrinsic_imu_path",
        "camera_convention": CAMERA_CONVENTION,
        "selection_method": "manual_view1_candidate_selection_v2",
        "coordinate_anchor": {
            "frame_index": 0,
            "frame_key": "frame_000000",
            "matches_pipeline_first_pose": True,
        },
        "requested_num_images": len(selected_images),
        "actual_num_images": len(selected_images),
        "selected_images": selected_images,
        "manual_audit": {
            "status": record["status"],
            "selected_candidate_ids": record["selected_candidate_ids"],
            "note": str(record.get("note", "")),
            "updated_at": record.get("updated_at"),
            "record_sha256": record_hash,
        },
    }
    _atomic_json(multiview / "selection.json", selection)
    _atomic_json(stage / "audited_selection.json", record)
    _update_pipeline_manifest(
        stage=stage,
        scene_id=scene_id,
        retained_images=retained_images,
        selected_count=len(selected_images),
        record_hash=record_hash,
    )
    _atomic_json(
        stage / ".audit_build.json",
        {
            "version": 1,
            "scene_id": scene_id,
            "status": "complete",
            "completed_at": _utc_now(),
            "audit_record_sha256": record_hash,
            "selected_candidate_ids": record["selected_candidate_ids"],
        },
    )
    _validate_scene(stage, record_hash)
    if target.exists():
        shutil.rmtree(target)
    os.replace(stage, target)


def _camera_item(item: dict[str, Any], *, scene_id: str) -> dict[str, Any]:
    try:
        frame_index = int(item["frame_index"])
        transform = item["transform_matrix"]
        intrinsic = item["intrinsic"]
        output_size = [int(value) for value in item["output_size"]]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid camera metadata for {scene_id}") from error
    if frame_index < 0:
        raise ValueError(f"Negative frame index for {scene_id}")
    if not _matrix_shape(transform, 4, 4) or not _matrix_shape(intrinsic, 3, 3):
        raise ValueError(f"Invalid camera matrix shape for {scene_id}")
    if len(output_size) != 2 or min(output_size) <= 0:
        raise ValueError(f"Invalid output size for {scene_id}")
    return {
        "frame_index": frame_index,
        "transform_matrix": transform,
        "intrinsic": intrinsic,
        "output_size": output_size,
    }


def _selection_image(
    *,
    order: int,
    item: dict[str, Any],
    camera: dict[str, Any],
    output_name: str,
) -> dict[str, Any]:
    transform = camera["transform_matrix"]
    entry = {
        "order": order,
        "role": "anchor" if order == 0 else "candidate",
        "frame_index": camera["frame_index"],
        "frame_key": f"frame_{camera['frame_index']:06d}",
        "output_file": output_name,
        "source_file": _safe_filename(
            item.get("source_file") or item.get("output_file")
        ),
        "output_size": camera["output_size"],
        "camera_position_m": [float(transform[index][3]) for index in range(3)],
        "camera_forward": [float(transform[index][2]) for index in range(3)],
        "transform_matrix": transform,
        "intrinsic": camera["intrinsic"],
        "distance_from_anchor_m": (
            0.0 if order == 0 else float(item.get("distance_from_view1_m", 0.0))
        ),
        "angle_from_anchor_deg": (
            0.0 if order == 0 else float(item.get("forward_angle_from_view1_deg", 0.0))
        ),
    }
    candidate_id = item.get("candidate_id")
    if candidate_id:
        entry["audit_candidate_id"] = str(candidate_id)
    if order > 0:
        entry["audit_metrics"] = {
            key: item[key]
            for key in (
                "rank",
                "object_baseline_angle_deg",
                "viewpoint_diversity",
                "view1_frustum_overlap",
                "shared_projected_objects",
                "view1_projected_objects",
                "object_coverage",
                "sharpness_score",
            )
            if key in item
        }
    return entry


def _update_pipeline_manifest(
    *,
    stage: Path,
    scene_id: str,
    retained_images: list[str],
    selected_count: int,
    record_hash: str,
) -> None:
    path = stage / "pipeline_manifest.json"
    payload = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.is_file()
        else {"scene_id": scene_id, "status": "complete"}
    )
    retained = [
        str(value)
        for value in payload.get("retained_files", [])
        if not str(value).startswith("multiview_images/")
    ]
    retained.extend(retained_images)
    retained.extend(
        [
            "multiview_images/selection.json",
            "audited_selection.json",
            ".audit_build.json",
        ]
    )
    payload["retained_files"] = sorted(set(retained))
    payload["manual_audited_multiview"] = {
        "status": "complete",
        "source": "ScanNet++ iPhone RGB",
        "selection_method": "manual_view1_candidate_selection_v2",
        "coordinate_anchor": {
            "frame_index": 0,
            "frame_key": "frame_000000",
            "matches_pipeline_first_pose": True,
        },
        "num_images": selected_count,
        "selection_path": "multiview_images/selection.json",
        "audit_record_sha256": record_hash,
        "completed_at": _utc_now(),
    }
    _atomic_json(path, payload)


def _scene_is_complete(scene_dir: Path, record_hash: str) -> bool:
    marker = scene_dir / ".audit_build.json"
    if not marker.is_file():
        return False
    try:
        payload = json.loads(marker.read_text(encoding="utf-8"))
        return (
            payload.get("status") == "complete"
            and payload.get("audit_record_sha256") == record_hash
            and _validate_scene(scene_dir, record_hash, raise_error=False)
        )
    except (OSError, json.JSONDecodeError):
        return False


def _validate_scene(
    scene_dir: Path,
    record_hash: str,
    *,
    raise_error: bool = True,
) -> bool:
    try:
        selection = json.loads(
            (scene_dir / "multiview_images/selection.json").read_text(
                encoding="utf-8"
            )
        )
        images = selection["selected_images"]
        if (
            selection.get("source") != "ScanNet++ iPhone RGB"
            or selection.get("camera_convention") != CAMERA_CONVENTION
            or selection.get("coordinate_anchor", {}).get("frame_index") != 0
            or len(images) not in {2, 3}
            or images[0].get("frame_index") != 0
            or selection.get("manual_audit", {}).get("record_sha256")
            != record_hash
        ):
            raise ValueError("selection metadata validation failed")
        for item in images:
            path = scene_dir / "multiview_images" / item["output_file"]
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(path)
        if not (scene_dir / "objects_oriented.json").is_file():
            raise FileNotFoundError(scene_dir / "objects_oriented.json")
        if not (scene_dir / "scannetpp_metadata.json").is_file():
            raise FileNotFoundError(scene_dir / "scannetpp_metadata.json")
        return True
    except Exception:
        if raise_error:
            raise
        return False


def _validate_output(output_scenes: Path, expected_scene_ids: list[str]) -> None:
    actual = sorted(path.name for path in output_scenes.iterdir() if path.is_dir())
    if actual != expected_scene_ids:
        raise ValueError(
            f"Audited output scene mismatch: expected={len(expected_scene_ids)} "
            f"actual={len(actual)}"
        )


def _matrix_shape(value: Any, rows: int, columns: int) -> bool:
    if not isinstance(value, list) or len(value) != rows:
        return False
    for row in value:
        if not isinstance(row, list) or len(row) != columns:
            return False
        if not all(
            isinstance(item, (int, float)) and math.isfinite(float(item))
            for item in row
        ):
            return False
    return True


def _safe_filename(value: Any) -> str:
    filename = str(value or "").strip()
    if not filename or filename != Path(filename).name:
        raise ValueError(f"Unsafe image filename: {value!r}")
    if Path(filename).suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise ValueError(f"Unsupported image filename: {filename}")
    return filename


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _json_sha256(payload: Any) -> str:
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


if __name__ == "__main__":
    main()
