"""Train, convert, and align the ScanNet++ Gaussian Splatting study condition."""

import argparse
import hashlib
import itertools
import json
import math
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .reviewed_materials import identity_mapping, load_review
from .server import Store, atomic_json

ITERATION = 30000
BOUNDS_VERSION = "target-bounds-20261026-v1"
SIGN_FLIP = np.diag([1., 1., -1., 1.])
EDGES = [(i, j) for i in range(8) for j in range(i + 1, 8) if (i ^ j) in (1, 2, 4)]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def point_cloud(root, scene_id):
    return root / scene_id / "point_cloud" / f"iteration_{ITERATION}" / "point_cloud.ply"


def train(args, rows):
    trainer = args.trainer.resolve()
    for row in rows:
        scene_id = row["scene_id"]
        if point_cloud(args.training_root, scene_id).is_file():
            continue
        dslr = args.scannetpp_root / scene_id / "dslr"
        transforms = dslr / "nerfstudio/transforms_undistorted.json"
        required = [transforms, dslr / "resized_undistorted_images",
                    *(dslr / "colmap" / name for name in ("cameras.txt", "images.txt", "points3D.txt"))]
        if transforms.is_file() and read_json(transforms).get("has_mask"):
            required.append(dslr / "resized_undistorted_masks")
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Incomplete authorized ScanNet++ DSLR inputs: {', '.join(missing)}")
        subprocess.run([
            args.training_python, str(trainer / "train.py"), "--data_root", str(args.scannetpp_root.resolve()),
            "--output_root", str(args.training_root.resolve()), "--scene_id", scene_id,
            "--iterations", str(ITERATION), "--save_iterations", str(ITERATION), "--test_every", str(ITERATION),
            "--densify_grad_threshold", "0.000075", "--densify_until_iter", "20000", "--antialiasing",
        ], cwd=trainer, check=True)


def project_box(points, pose, camera):
    homogeneous = np.c_[points, np.ones(8)]
    camera_points = (np.linalg.inv(pose) @ homogeneous.T).T[:, :3]
    near = 0.03
    visible = [point for point in camera_points if point[2] >= near]
    for start, end in ((camera_points[i], camera_points[j]) for i, j in EDGES):
        if (start[2] >= near) != (end[2] >= near):
            visible.append(start + (end - start) * ((near - start[2]) / (end[2] - start[2])))
    if not visible:
        return None
    pixels = (np.asarray(camera["intrinsic"]) @ np.asarray(visible).T).T
    uv = pixels[:, :2] / pixels[:, 2:3] / camera["output_size"]
    low, high = np.maximum(uv.min(axis=0), 0), np.minimum(uv.max(axis=0), 1)
    return np.r_[low, high].tolist() if np.all(high > low) else None


def bounds(store, scene, row, structured, selection, source_to_task):
    objects = scene["objects"]
    scene_path = store.root / "scenes" / row["scene_key"]
    source_material = scene_path / "source_material"
    original_mapping = source_material / "description_objects.json"
    if original_mapping.is_file() and row.get("target_id_map"):
        mapping = identity_mapping(row, scene_path, load_review(store.materials_root), store.materials_root)
        points_by_id = {}
        for identifier, mapped in mapping.items():
            box = mapped["first_person"]["bbox_3d"]
            corners = box.get("obb", {}).get("corners")
            if corners is None:
                aabb = box["aabb"]
                corners = list(itertools.product(*zip(aabb["min"], aabb["max"])))
            points_by_id[identifier] = np.asarray(corners)
    else:
        points_by_id = {}
        for item in structured["instances"]:
            centers = np.asarray(item["center_continuous"])
            half = np.asarray(item["size_continuous"]) / 2
            points_by_id[item["id"]] = np.asarray(list(itertools.product(*zip(centers-half, centers+half))))
    signature = "|".join(f"{obj['id']}:{obj['label']}" for obj in objects)
    images, splats = {}, {}
    for obj in objects:
        identifier = obj["id"]
        points = points_by_id[identifier]
        if points.shape != (8, 3) or not np.isfinite(points).all():
            raise ValueError(f"Invalid reference bounds: {row['scene_id']}/{identifier}")
        boxes = [
            project_box(points, source_to_task @ np.asarray(camera["transform_matrix"]), camera)
            if index in obj["observed_in"] else None
            for index, camera in enumerate(selection, 1)
        ]
        images[identifier] = {"label": obj["label"], "views": boxes}
        splats[identifier] = {"label": obj["label"], "corners": (points * [1, 1, -1]).tolist()}
    return (
        {"version": BOUNDS_VERSION, "scene_id": row["scene_id"], "image_names": scene["image_names"],
         "variants": {signature: images}},
        {"version": BOUNDS_VERSION, "variants": {signature: splats}},
    )


def convert_ply(source, target, scratch, node):
    from plyfile import PlyData, PlyElement

    vertices = PlyData.read(source, mmap=True)["vertex"].data
    valid = np.logical_and.reduce([np.isfinite(vertices[field]) for field in vertices.dtype.names])
    if not len(vertices) or valid.sum() < .999 * len(vertices):
        raise ValueError(f"Invalid Gaussian vertex data: {source}")
    if not valid.all():
        vertices = vertices[valid]
    if len(vertices) > 1_500_000:
        indices = np.argpartition(vertices["opacity"], len(vertices) - 1_500_000)[-1_500_000:]
        vertices = vertices[np.sort(indices)]
    selected = scratch / "selected.ply"
    PlyData([PlyElement.describe(vertices, "vertex")], text=False, byte_order="<").write(selected)
    result = subprocess.run([
        node, "--max-old-space-size=12288", str(Path(__file__).with_name("convert_gaussians.mjs")),
        str(selected), str(target), "--sh-degree", "2", "--compression-level", "1",
        "--minimum-alpha", "1", "--min-gaussians", "1",
    ], stdout=subprocess.PIPE, text=True, check=True)
    metadata = json.loads(result.stdout)
    if not len(vertices) * .9 <= metadata["gaussians"] <= len(vertices):
        raise ValueError(f"Unexpected opacity filtering: {source}")
    with target.open("rb") as stream:
        sha256 = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha256.update(block)
        metadata["sha256"] = sha256.hexdigest()
    return metadata


def build_asset(args, store, row, overrides):
    from scipy.spatial.transform import Rotation

    scene_id = row["scene_id"]
    scene = store.scenes[row["scene_key"]]
    scene_dir = store.root / "scenes" / row["scene_key"]
    structured = read_json(scene_dir / "source_structured.json")
    selection = read_json(scene_dir / "source_material/source_selection.json")["selected_images"]
    frame = structured["coordinate_frame"]
    source_to_task = np.eye(4)
    source_to_task[:3, :3] = frame["basis_rows_source"]
    source_to_task[:3, 3] = -np.asarray(frame["origin_before_centering"])
    transform = SIGN_FLIP @ source_to_task
    rotation = transform[:3, :3]
    if not (np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6)
            and np.isclose(np.linalg.det(rotation), 1, atol=1e-6)):
        raise ValueError(f"Invalid source-to-Three.js rotation: {scene_id}")
    first = selection[0]
    camera_pose = transform @ np.asarray(first["transform_matrix"])
    position = camera_pose[:3, 3]
    forward = camera_pose[:3, 2]
    forward = forward / np.linalg.norm(forward)
    centers = np.array([obj["center_continuous"] for obj in structured["instances"]]) * [1, 1, -1]
    distance = max(.5, float(np.dot(centers.mean(axis=0) - position, forward)))
    if scene_id in overrides:
        position = (transform @ np.r_[overrides[scene_id]["source_position"], 1])[:3]
    width, height = first["output_size"]
    focal_y = first["intrinsic"][1][1]
    image_bounds, gaussian_bounds = bounds(store, scene, row, structured, selection, source_to_task)

    source = point_cloud(args.training_root, scene_id)
    directory = store.materials_root / "gaussian" / "assets" / scene_id
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".convert-", dir=directory) as scratch:
        scratch = Path(scratch)
        converted = scratch / "scene.ksplat"
        metadata = convert_ply(source, converted, scratch, args.node)
        config = {
            "format": "ksplat", "spherical_harmonics_degree": 2, "antialiased": True,
            **{key: metadata[key] for key in ("gaussians", "bytes", "sha256")},
            "transform": {"position": transform[:3, 3].tolist(),
                          "rotation": Rotation.from_matrix(rotation).as_quat().tolist(), "scale": [1, 1, 1]},
            "camera": {"position": position.tolist(), "look_at": (position + forward * distance).tolist(),
                       "up": [0, 1, 0], "near": .1, "fov_y": math.degrees(2 * math.atan(height / (2 * focal_y))),
                       "reference_aspect": width / height},
            "navigation": {"min_distance": .15, "max_distance": max(12, distance * 4)},
            "target_highlights": gaussian_bounds,
        }
        converted.replace(directory / "scene.ksplat")
        atomic_json(directory / "render.json", config)
    atomic_json(store.materials_root / "target-highlights" / f"{scene_id}.json", image_bounds)
    print(f"Prepared browser assets for {row['code']}: {scene_id}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    training = sub.add_parser("train")
    training.add_argument("--trainer", type=Path, required=True, help="ScanNet++ 3DGS-demo checkout")
    training.add_argument("--scannetpp-root", type=Path, required=True)
    training.add_argument("--training-python", default=sys.executable)
    conversion = sub.add_parser("convert")
    conversion.add_argument("--node", default="node")
    conversion.add_argument("--camera-overrides", type=Path, help="Optional reviewed source-frame camera positions")
    for command in (training, conversion):
        command.add_argument("--data-dir", type=Path, required=True)
        command.add_argument("--materials-root", type=Path)
        command.add_argument("--training-root", type=Path, required=True)
        command.add_argument("--scene", action="append", help="Scene ID or study code; defaults to all 20 scenes")
    args = parser.parse_args()
    store = Store(args.data_dir, materials_root=args.materials_root)
    if not store.study_plan:
        parser.error("Prepare the study plan first.")
    rows = store.study_plan["scenes"]
    if args.scene:
        identifiers = {value for row in rows for value in (row["scene_id"], row["code"])}
        if unknown := set(args.scene) - identifiers:
            parser.error(f"Unknown scene(s): {', '.join(sorted(unknown))}")
        rows = [row for row in rows if row["scene_id"] in args.scene or row["code"] in args.scene]
    if args.command == "train":
        train(args, rows)
    else:
        if store.study_plan.get("ready_for_formal_collection"):
            parser.error("Build browser assets before enabling collection. Use a separate workspace for replacements.")
        overrides = read_json(args.camera_overrides) if args.camera_overrides else {}
        for row in rows:
            build_asset(args, store, row, overrides)


if __name__ == "__main__":
    main()
