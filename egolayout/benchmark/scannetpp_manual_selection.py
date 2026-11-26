"""Build incremental, offline ScanNet++ manual candidate-selection packages."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import sys
from typing import Any
import zipfile


LOGGER = logging.getLogger(__name__)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass(frozen=True)
class SceneRecord:
    scene_id: str
    manifest_path: Path
    scene_dir: Path
    manifest: dict[str, Any]
    scene: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Package newly completed ScanNet++ candidate scenes into an offline "
            "manual-selection interface."
        )
    )
    parser.add_argument(
        "--candidate-root",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--template",
        type=Path,
        default=Path(__file__).with_name("scannetpp_manual_selection_template.html"),
    )
    parser.add_argument(
        "--max-scenes",
        type=int,
        default=0,
        help="Maximum new scenes in this package; 0 packages every available scene.",
    )
    parser.add_argument(
        "--scene-id",
        action="append",
        default=[],
        help="Optionally restrict packaging to one or more scene IDs.",
    )
    parser.add_argument(
        "--package-prefix",
        default="scannetpp_manual_selection",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    result = build_incremental_package(
        candidate_root=args.candidate_root,
        output_root=args.output_root,
        template_path=args.template,
        max_scenes=args.max_scenes,
        requested_scene_ids=args.scene_id,
        package_prefix=args.package_prefix,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


def build_incremental_package(
    *,
    candidate_root: Path,
    output_root: Path,
    template_path: Path,
    max_scenes: int = 0,
    requested_scene_ids: list[str] | None = None,
    package_prefix: str = "scannetpp_manual_selection",
    dry_run: bool = False,
) -> dict[str, Any]:
    candidate_root = candidate_root.resolve()
    output_root = output_root.resolve()
    template_path = template_path.resolve()
    if max_scenes < 0:
        raise ValueError("max_scenes must be non-negative")
    if not package_prefix.strip():
        raise ValueError("package_prefix must not be empty")
    if not (candidate_root / "scenes").is_dir():
        raise FileNotFoundError(f"Missing candidate scenes: {candidate_root / 'scenes'}")
    if not (candidate_root / "manifests").is_dir():
        raise FileNotFoundError(
            f"Missing candidate manifests: {candidate_root / 'manifests'}"
        )
    if not template_path.is_file():
        raise FileNotFoundError(f"Missing HTML template: {template_path}")

    output_root.mkdir(parents=True, exist_ok=True)
    lock_path = output_root / ".package.lock"
    with lock_path.open("w", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                f"Another package builder is already using {output_root}"
            ) from error
        return _build_locked(
            candidate_root=candidate_root,
            output_root=output_root,
            template_path=template_path,
            max_scenes=max_scenes,
            requested_scene_ids=requested_scene_ids or [],
            package_prefix=package_prefix.strip(),
            dry_run=dry_run,
        )


def _build_locked(
    *,
    candidate_root: Path,
    output_root: Path,
    template_path: Path,
    max_scenes: int,
    requested_scene_ids: list[str],
    package_prefix: str,
    dry_run: bool,
) -> dict[str, Any]:
    ledger_path = output_root / "generated_scenes.jsonl"
    generated = _load_generated_scene_ids(ledger_path)
    records, skipped_invalid = _discover_records(
        candidate_root=candidate_root,
        generated=generated,
        requested_scene_ids=requested_scene_ids,
    )
    available_new = len(records)
    if max_scenes > 0:
        records = records[:max_scenes]

    plan = {
        "status": "dry_run" if dry_run else "ready",
        "candidate_root": str(candidate_root),
        "output_root": str(output_root),
        "previously_packaged": len(generated),
        "available_new": available_new,
        "selected_for_package": len(records),
        "skipped_invalid": skipped_invalid,
        "scene_ids": [record.scene_id for record in records],
    }
    if dry_run or not records:
        if not records:
            plan["status"] = "no_new_scenes"
        return plan

    package_id = _new_package_id(output_root, package_prefix)
    staging_root = output_root / ".staging" / package_id
    archive_path = output_root / f"{package_id}.zip"
    partial_archive = output_root / f".{package_id}.zip.part"
    if staging_root.exists() or archive_path.exists() or partial_archive.exists():
        raise FileExistsError(f"Package path collision: {package_id}")

    LOGGER.info(
        "Building manual-selection package: package=%s scenes=%d",
        package_id,
        len(records),
    )
    staging_root.mkdir(parents=True)
    try:
        package_scenes = [
            _copy_scene(record=record, staging_root=staging_root)
            for record in records
        ]
        generated_at = _utc_now()
        package_metadata = {
            "schema_version": 1,
            "package_id": package_id,
            "generated_at": generated_at,
            "scene_count": len(package_scenes),
            "selection_rule": {
                "minimum_candidates": 1,
                "maximum_candidates": 2,
                "allow_unusable": True,
            },
            "scene_ids": [scene["scene_id"] for scene in package_scenes],
            "offline_entrypoint": "index.html",
            "selection_export_schema": "metadata/selection_schema.json",
        }
        _write_package_files(
            staging_root=staging_root,
            template_path=template_path,
            package_metadata=package_metadata,
            scenes=package_scenes,
        )
        _write_zip(staging_root=staging_root, partial_archive=partial_archive)
        os.replace(partial_archive, archive_path)
        records_to_append = [
            {
                "scene_id": record.scene_id,
                "package_id": package_id,
                "archive": str(archive_path),
                "generated_at": generated_at,
                "source_manifest_sha256": _sha256(record.manifest_path),
                "status": "packaged",
            }
            for record in records
        ]
        _update_ledger(ledger_path, records_to_append)
    except Exception:
        partial_archive.unlink(missing_ok=True)
        raise
    finally:
        if staging_root.exists():
            shutil.rmtree(staging_root)

    LOGGER.info("Package complete: %s", archive_path)
    return {
        **plan,
        "status": "complete",
        "package_id": package_id,
        "archive": str(archive_path),
        "archive_size_bytes": archive_path.stat().st_size,
        "ledger": str(ledger_path),
    }


def _discover_records(
    *,
    candidate_root: Path,
    generated: set[str],
    requested_scene_ids: list[str],
) -> tuple[list[SceneRecord], list[dict[str, str]]]:
    requested = set(requested_scene_ids)
    discovered: list[SceneRecord] = []
    skipped_invalid: list[dict[str, str]] = []
    seen_requested: set[str] = set()
    for manifest_path in sorted((candidate_root / "manifests").glob("*.json")):
        scene_id = manifest_path.stem
        if requested and scene_id not in requested:
            continue
        seen_requested.add(scene_id)
        if scene_id in generated:
            continue
        try:
            discovered.append(
                _load_scene_record(
                    candidate_root=candidate_root,
                    manifest_path=manifest_path,
                    expected_scene_id=scene_id,
                )
            )
        except Exception as error:
            LOGGER.warning("Skipping incomplete scene %s: %s", scene_id, error)
            skipped_invalid.append(
                {
                    "scene_id": scene_id,
                    "error": f"{type(error).__name__}: {error}",
                }
            )
    missing_requested = sorted(requested - seen_requested)
    if missing_requested:
        raise ValueError(
            "Requested scenes have no completed manifest: "
            + ", ".join(missing_requested)
        )
    return discovered, skipped_invalid


def _load_scene_record(
    *,
    candidate_root: Path,
    manifest_path: Path,
    expected_scene_id: str,
) -> SceneRecord:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    scenes = payload.get("scenes")
    if (
        int(payload.get("scene_count", -1)) != 1
        or not isinstance(scenes, list)
        or len(scenes) != 1
        or not isinstance(scenes[0], dict)
    ):
        raise ValueError("manifest must contain exactly one scene")
    scene = scenes[0]
    if str(scene.get("scene_id", "")) != expected_scene_id:
        raise ValueError("manifest scene ID does not match its filename")

    scene_dir = candidate_root / "scenes" / expected_scene_id
    if not scene_dir.is_dir():
        raise FileNotFoundError(f"missing scene image directory: {scene_dir}")

    anchor = scene.get("anchor")
    candidates = scene.get("candidates")
    if not isinstance(anchor, dict):
        raise ValueError("missing View1 metadata")
    if not isinstance(candidates, list) or not 1 <= len(candidates) <= 10:
        raise ValueError("candidate count must be in [1, 10]")
    image_items = [anchor, *candidates]
    filenames: set[str] = set()
    for item in image_items:
        if not isinstance(item, dict):
            raise ValueError("camera metadata must be an object")
        filename = _safe_filename(item.get("output_file"))
        if filename in filenames:
            raise ValueError(f"duplicate image filename: {filename}")
        filenames.add(filename)
        image_path = scene_dir / filename
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
            raise FileNotFoundError(f"missing candidate image: {image_path}")
    expected_images = len(candidates) + 1
    if int(payload.get("image_count", -1)) != expected_images:
        raise ValueError("manifest image_count does not match scene metadata")
    return SceneRecord(
        scene_id=expected_scene_id,
        manifest_path=manifest_path,
        scene_dir=scene_dir,
        manifest=payload,
        scene=scene,
    )


def _copy_scene(*, record: SceneRecord, staging_root: Path) -> dict[str, Any]:
    scene_images = staging_root / "images" / record.scene_id
    source_manifests = staging_root / "metadata" / "source_manifests"
    scene_images.mkdir(parents=True, exist_ok=True)
    source_manifests.mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        record.manifest_path,
        source_manifests / f"{record.scene_id}.json",
    )

    anchor = _copy_camera_item(
        item=record.scene["anchor"],
        scene_id=record.scene_id,
        scene_dir=record.scene_dir,
        output_dir=scene_images,
        candidate_id="view1",
    )
    raw_candidates = sorted(
        record.scene["candidates"],
        key=lambda item: (
            int(item.get("rank", sys.maxsize)),
            int(item.get("frame_index", sys.maxsize)),
        ),
    )
    candidates = [
        _copy_camera_item(
            item=item,
            scene_id=record.scene_id,
            scene_dir=record.scene_dir,
            output_dir=scene_images,
            candidate_id=(
                f"candidate_{index:02d}_frame_"
                f"{int(item.get('frame_index', -1)):06d}"
            ),
        )
        for index, item in enumerate(raw_candidates, start=1)
    ]
    return {
        "scene_id": record.scene_id,
        "view1": anchor,
        "candidates": candidates,
        "candidate_count": len(candidates),
        "source_manifest": (
            f"metadata/source_manifests/{record.scene_id}.json"
        ),
        "source_manifest_sha256": _sha256(record.manifest_path),
    }


def _copy_camera_item(
    *,
    item: dict[str, Any],
    scene_id: str,
    scene_dir: Path,
    output_dir: Path,
    candidate_id: str,
) -> dict[str, Any]:
    filename = _safe_filename(item.get("output_file"))
    source = scene_dir / filename
    target = output_dir / filename
    shutil.copy2(source, target)
    normalized = json.loads(json.dumps(item))
    normalized["candidate_id"] = candidate_id
    normalized["source_file"] = filename
    normalized["image_path"] = f"images/{scene_id}/{filename}"
    return normalized


def _write_package_files(
    *,
    staging_root: Path,
    template_path: Path,
    package_metadata: dict[str, Any],
    scenes: list[dict[str, Any]],
) -> None:
    assets_dir = staging_root / "assets"
    metadata_dir = staging_root / "metadata"
    assets_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(template_path, staging_root / "index.html")
    _write_json(metadata_dir / "package_manifest.json", package_metadata)
    _write_json(metadata_dir / "scenes.json", scenes)
    _write_json(metadata_dir / "selection_schema.json", _selection_schema())
    data_js = (
        "window.SCANNETPP_PACKAGE = "
        + json.dumps(package_metadata, ensure_ascii=False, separators=(",", ":"))
        + ";\nwindow.SCANNETPP_SCENES = "
        + json.dumps(scenes, ensure_ascii=False, separators=(",", ":"))
        + ";\n"
    )
    (assets_dir / "scenes.js").write_text(data_js, encoding="utf-8")


def _selection_schema() -> dict[str, Any]:
    camera_schema = {
        "type": "object",
        "required": [
            "candidate_id",
            "image_path",
            "frame_index",
            "transform_matrix",
            "intrinsic",
        ],
        "additionalProperties": True,
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "ScanNet++ manual multiview selection",
        "type": "object",
        "required": [
            "schema_version",
            "package_id",
            "exported_at",
            "scenes",
        ],
        "properties": {
            "schema_version": {"const": 1},
            "package_id": {"type": "string"},
            "exported_at": {"type": "string"},
            "scenes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": [
                        "scene_id",
                        "status",
                        "view1",
                        "selected_candidates",
                    ],
                    "properties": {
                        "scene_id": {"type": "string"},
                        "status": {
                            "enum": ["pending", "selected", "unusable"]
                        },
                        "view1": camera_schema,
                        "selected_candidates": {
                            "type": "array",
                            "minItems": 0,
                            "maxItems": 2,
                            "items": camera_schema,
                        },
                        "note": {"type": "string"},
                    },
                },
            },
        },
    }


def _write_zip(*, staging_root: Path, partial_archive: Path) -> None:
    partial_archive.parent.mkdir(parents=True, exist_ok=True)
    partial_archive.unlink(missing_ok=True)
    files = sorted(path for path in staging_root.rglob("*") if path.is_file())
    with zipfile.ZipFile(
        partial_archive,
        mode="w",
        compression=zipfile.ZIP_STORED,
        allowZip64=True,
    ) as archive:
        for index, path in enumerate(files, start=1):
            archive.write(path, arcname=path.relative_to(staging_root).as_posix())
            if index % 250 == 0:
                LOGGER.info("Archive progress: %d/%d files", index, len(files))
    with partial_archive.open("rb") as handle:
        os.fsync(handle.fileno())


def _load_generated_scene_ids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    generated: set[str] = set()
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid ledger JSON at {path}:{line_number}"
            ) from error
        if payload.get("status") == "packaged":
            scene_id = str(payload.get("scene_id", "")).strip()
            if scene_id:
                generated.add(scene_id)
    return generated


def _update_ledger(path: Path, new_records: list[dict[str, Any]]) -> None:
    existing: list[dict[str, Any]] = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                existing.append(json.loads(line))
    by_scene = {
        str(record["scene_id"]): record
        for record in existing
        if str(record.get("scene_id", "")).strip()
    }
    for record in new_records:
        by_scene[str(record["scene_id"])] = record
    ordered = [by_scene[scene_id] for scene_id in sorted(by_scene)]
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in ordered:
            handle.write(
                json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
            )
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _new_package_id(output_root: Path, package_prefix: str) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    candidate = f"{package_prefix}_{timestamp}"
    suffix = 1
    while (
        (output_root / f"{candidate}.zip").exists()
        or (output_root / ".staging" / candidate).exists()
    ):
        suffix += 1
        candidate = f"{package_prefix}_{timestamp}_{suffix:02d}"
    return candidate


def _safe_filename(value: Any) -> str:
    filename = str(value or "").strip()
    if (
        not filename
        or filename != Path(filename).name
        or Path(filename).suffix.lower() not in IMAGE_SUFFIXES
    ):
        raise ValueError(f"Unsafe or unsupported image filename: {value!r}")
    return filename


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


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
