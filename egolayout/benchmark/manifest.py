from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_SCANNET_ROOT = Path("data/scannetpp/pipeline_processed")
DEFAULT_EGO4D_ROOT = Path("data/ego4d/pipeline_processed")


def build_manifest(
    output_path: Path | str,
    scannet_root: Path | str = DEFAULT_SCANNET_ROOT,
    ego4d_root: Path | str = DEFAULT_EGO4D_ROOT,
    ego4d_count: int | None = None,
    seed: int = 20260723,
    scannet_count: int | None = None,
    ego4d_audit: Path | None = None,
    scannet_audit: Path | None = None,
) -> dict[str, Any]:
    scannet_root = Path(scannet_root).resolve()
    ego4d_root = Path(ego4d_root).resolve()
    scannet_all = discover_scenes(scannet_root, "scannetpp")
    ego4d_all = discover_scenes(ego4d_root, "ego4d")
    scannet_all = apply_audit(scannet_all, scannet_audit)
    ego4d_all = apply_audit(ego4d_all, ego4d_audit)
    if scannet_count is not None and scannet_count < 0:
        raise ValueError("scannet_count must be non-negative or None")
    if scannet_count and scannet_count > len(scannet_all):
        raise ValueError(
            f"Requested {scannet_count} ScanNet++ scenes, only {len(scannet_all)} are eligible"
        )
    if ego4d_count is not None and ego4d_count < 0:
        raise ValueError("ego4d_count must be non-negative")
    if ego4d_count is not None and ego4d_count > len(ego4d_all):
        raise ValueError(
            f"Requested {ego4d_count} Ego4D scenes, only {len(ego4d_all)} are eligible"
        )
    if scannet_count:
        sampled_scannet = random.Random(seed).sample(scannet_all, scannet_count)
        scannet = sorted(sampled_scannet, key=lambda item: item["scene_id"])
    else:
        scannet = scannet_all
    sampled_ego4d = ego4d_all if ego4d_count is None else random.Random(seed).sample(ego4d_all, ego4d_count)
    ego4d = sorted(sampled_ego4d, key=lambda item: item["scene_id"])
    scenes = scannet + ego4d
    if not scenes:
        raise ValueError("The selected benchmark contains no eligible scenes.")
    manifest = {
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "roots": {"scannetpp": str(scannet_root), "ego4d": str(ego4d_root)},
        "selection": {
            "scannetpp": (
                "all eligible scenes"
                if not scannet_count
                else f"deterministic random sample of {scannet_count}"
            ),
            "ego4d": "all eligible scenes" if ego4d_count is None else f"deterministic random sample of {ego4d_count}",
        },
        "counts": {
            "scannetpp": len(scannet),
            "scannetpp_eligible": len(scannet_all),
            "scannetpp_selected": len(scannet),
            "ego4d_eligible": len(ego4d_all),
            "ego4d_selected": len(ego4d),
            "total": len(scenes),
        },
        "scenes": scenes,
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(output_path, manifest)
    return manifest


def apply_audit(scenes, audit_path):
    if audit_path is None:
        return scenes
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if "final_scene_ids" in audit:
        reviewed = audit["final_scene_ids"]
    elif "scenes" in audit:
        if any(item["status"] not in {"accepted", "rejected"} for item in audit["scenes"]):
            raise ValueError(f"Complete all review decisions in {audit_path}.")
        reviewed = [item["scene_id"] for item in audit["scenes"] if item["status"] == "accepted"]
    else:
        raise ValueError(f"An accepted-scene list is required in {audit_path}.")
    if not isinstance(reviewed, list) or not reviewed or any(not isinstance(item, str) for item in reviewed):
        raise ValueError(f"Invalid accepted-scene list in {audit_path}.")
    requested = set(reviewed)
    if len(requested) != len(reviewed):
        raise ValueError(f"Duplicate accepted scene IDs in {audit_path}.")
    missing = requested - {scene["scene_id"] for scene in scenes}
    if missing:
        raise ValueError(f"{len(missing)} audited scene(s) lack valid inputs: {sorted(missing)[:5]}")
    return [scene for scene in scenes if scene["scene_id"] in requested]


def discover_scenes(root: Path, source: str) -> list[dict[str, Any]]:
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")
    scenes: list[dict[str, Any]] = []
    for scene_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        selection_path = scene_dir / "multiview_images" / "selection.json"
        gt_path = scene_dir / "objects_oriented.json"
        if not gt_path.is_file():
            gt_path = scene_dir / "objects.json"
        if not selection_path.is_file() or not gt_path.is_file():
            continue
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        if source == "scannetpp" and not _is_eligible_scannetpp_selection(selection):
            continue
        image_paths = _ordered_images(scene_dir / "multiview_images", selection_path)
        if len(image_paths) < 2:
            continue
        image_paths = image_paths[:3]
        scenes.append(
            {
                "scene_id": scene_dir.name,
                "source": source,
                "scene_dir": str(scene_dir.resolve()),
                "selection_path": str(selection_path.resolve()),
                "selection_sha256": _sha256(selection_path),
                "ground_truth_source_path": str(gt_path.resolve()),
                "ground_truth_source_sha256": _sha256(gt_path),
                "images": [
                    {
                        "path": str(path.resolve()),
                        "name": path.name,
                        "size_bytes": path.stat().st_size,
                        "mtime_ns": path.stat().st_mtime_ns,
                    }
                    for path in image_paths
                ],
            }
        )
    return scenes


def _is_eligible_scannetpp_selection(selection: Any) -> bool:
    if not isinstance(selection, dict):
        return False
    if (
        selection.get("source") != "ScanNet++ iPhone RGB"
        or selection.get("camera_convention")
        != "opencv_c2w_x_right_y_down_z_forward"
        or selection.get("coordinate_anchor", {}).get("frame_index") != 0
    ):
        return False
    images = selection.get("selected_images")
    return (
        isinstance(images, list)
        and len(images) in {2, 3}
        and isinstance(images[0], dict)
        and images[0].get("frame_index") == 0
    )


def load_manifest(path: Path | str) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if value.get("version") != 1 or not isinstance(value.get("scenes"), list):
        raise ValueError(f"Unsupported evaluation manifest: {path}")
    return value


def _ordered_images(image_dir: Path, selection_path: Path) -> list[Path]:
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    entries = selection.get("selected_images", []) if isinstance(selection, dict) else selection
    if isinstance(entries, list):
        entries = sorted(
            (item for item in entries if isinstance(item, dict)),
            key=lambda item: item.get("order", 0),
        )
        paths = [image_dir / str(item.get("output_file", "")) for item in entries]
        paths = [path for path in paths if path.is_file()]
        if paths:
            return paths
    extensions = {".jpg", ".jpeg", ".png", ".webp"}
    return sorted(path for path in image_dir.iterdir() if path.suffix.lower() in extensions)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)
