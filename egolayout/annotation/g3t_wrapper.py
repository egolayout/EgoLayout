"""Wrapper for running G3T feed-forward geometry prediction.

This module keeps the public output contract compatible with ``src.vggt_wrapper``:
``camera_pose.npy``, ``depth.npy``, ``point_map.npy``, and ``point_conf.npy``.
It imports the official G3T code at runtime and does not modify the checkout.
"""

from __future__ import annotations

import gc
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


LOGGER = logging.getLogger(__name__)

DEFAULT_G3T_MODEL = "checkpoints/g3t"
DEFAULT_G3T_REPO = "third_party/g3t"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class G3TLongConfig:
    """Runtime configuration for the G3T-Long wrapper."""

    model_path: str = DEFAULT_G3T_MODEL
    repo_path: str = DEFAULT_G3T_REPO
    config_path: str = "third_party/g3t/vggt_long/configs/g3t_long.yaml"
    points_source: str = "point_head"
    chunk_size: int = 50
    overlap: int = 5
    loop_chunk_size: int = 3
    loop_enable: bool = True
    conf_thresh_multiplier_for_alignment: float = 0.1
    conf_thresh_multiplier_for_viz: float = 0.75
    keep_cache: bool = True


@dataclass(frozen=True)
class G3TDependencies:
    """Runtime dependencies imported from the official G3T stack."""

    np: Any
    torch: Any
    functional: Any
    g3t_cls: Any
    load_and_preprocess_images_square: Any
    pose_encoding_to_extri_intri: Any
    make_4x4: Any
    unproject_depth_map_to_point_map: Any


def run_g3t_long(
    frame_dir: str | Path,
    output_dir: str | Path,
    model_path: str | Path | None = None,
    repo_path: str | Path | None = None,
    config_path: str | Path | None = None,
    points_source: str | None = None,
    chunk_size: int = 50,
    overlap: int = 5,
    loop_chunk_size: int = 3,
    loop_enable: bool = True,
    conf_thresh_multiplier_for_alignment: float = 0.1,
    conf_thresh_multiplier_for_viz: float = 0.75,
    keep_cache: bool = True,
) -> dict[str, Path]:
    """Run official G3T-Long and save dense point maps and camera poses.

    G3T-Long processes long videos in overlapping feed-forward chunks, aligns the
    chunks, then this wrapper stitches the aligned chunk point maps back into one
    dense ``point_map.npy`` / ``point_conf.npy`` sequence for Stage 3/4.
    """

    frame_dir = Path(frame_dir).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    _configure_file_logging(output_dir / "g3t_long.log")

    selected_model_path = Path(model_path or os.environ.get("G3T_MODEL", DEFAULT_G3T_MODEL))
    selected_repo_path = Path(repo_path or os.environ.get("G3T_REPO", DEFAULT_G3T_REPO)).resolve()
    selected_config_path = Path(
        config_path
        or os.environ.get(
            "G3T_LONG_CONFIG",
            selected_repo_path / "vggt_long/configs/g3t_long.yaml",
        )
    ).resolve()
    if selected_model_path.exists():
        selected_model_path = selected_model_path.resolve()

    config = G3TLongConfig(
        model_path=str(selected_model_path),
        repo_path=str(selected_repo_path),
        config_path=str(selected_config_path),
        points_source=str(points_source or os.environ.get("G3T_POINTS_SOURCE", "point_head")),
        chunk_size=int(chunk_size),
        overlap=int(overlap),
        loop_chunk_size=int(loop_chunk_size),
        loop_enable=bool(loop_enable),
        conf_thresh_multiplier_for_alignment=float(conf_thresh_multiplier_for_alignment),
        conf_thresh_multiplier_for_viz=float(conf_thresh_multiplier_for_viz),
        keep_cache=bool(keep_cache),
    )
    _validate_g3t_long_config(config)
    frame_paths = _collect_frame_paths(frame_dir)

    LOGGER.info("Starting G3T-Long wrapper")
    LOGGER.info("Frame directory: %s", frame_dir)
    LOGGER.info("Output directory: %s", output_dir)
    LOGGER.info("Model: %s", config.model_path)
    LOGGER.info("Official repo: %s", config.repo_path)
    LOGGER.info("Chunk size / overlap: %d / %d", config.chunk_size, config.overlap)
    LOGGER.info("Discovered %d input frames", len(frame_paths))

    deps = _load_g3t_long_dependencies(config.repo_path)
    official_config = _load_official_g3t_long_config(
        deps=deps,
        repo_path=Path(config.repo_path),
        config_path=Path(config.config_path),
    )
    _configure_official_g3t_long_config(
        official_config=official_config,
        config=config,
        repo_path=Path(config.repo_path),
    )
    _validate_g3t_long_loop_runtime(official_config=official_config)
    _patch_g3t_long_adapter_load(deps=deps)

    previous_cwd = Path.cwd()
    g3t_long_obj = None
    try:
        # Official loop modules resolve the bundled DINO repository relative to cwd.
        os.chdir(config.repo_path)
        g3t_long_obj = deps.g3t_long_cls(
            str(frame_dir),
            str(output_dir),
            official_config,
            conf_thresh_multiplier=config.conf_thresh_multiplier_for_alignment,
        )
        intrinsic, camera_pose, w2g, c2g = g3t_long_obj.run()
        point_map, point_conf = _collect_g3t_long_dense_outputs(
            g3t_long_obj=g3t_long_obj,
            num_frames=len(frame_paths),
            np=deps.np,
        )
        saved_paths = _save_g3t_long_outputs(
            output_dir=output_dir,
            config=config,
            point_map=point_map,
            point_conf=point_conf,
            intrinsic=intrinsic,
            camera_pose=camera_pose,
            w2g=w2g,
            c2g=c2g,
            g3t_long_obj=g3t_long_obj,
            deps=deps,
        )
    finally:
        if g3t_long_obj is not None and not config.keep_cache:
            g3t_long_obj.close()
        os.chdir(previous_cwd)
        _release_cuda_memory(deps=deps, device="cuda" if deps.torch.cuda.is_available() else "cpu")

    LOGGER.info("Saved G3T-Long outputs to %s", output_dir)
    return saved_paths


def _validate_g3t_long_config(config: G3TLongConfig) -> None:
    if config.points_source not in {"point_head", "depth_head"}:
        raise ValueError("points_source must be 'point_head' or 'depth_head'.")
    if config.chunk_size < 1:
        raise ValueError("chunk_size must be greater than or equal to 1.")
    if config.overlap < 0:
        raise ValueError("overlap must be greater than or equal to 0.")
    if config.overlap >= config.chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")
    if config.loop_chunk_size < 1:
        raise ValueError("loop_chunk_size must be greater than or equal to 1.")


@dataclass(frozen=True)
class G3TLongDependencies:
    np: Any
    torch: Any
    g3t_cls: Any
    g3t_adapter_cls: Any
    g3t_long_cls: Any
    load_config: Any
    sim3utils: Any


def _load_g3t_long_dependencies(repo_path: str) -> G3TLongDependencies:
    if repo_path and repo_path not in sys.path:
        sys.path.insert(0, repo_path)
    try:
        import numpy as np
        import torch
        from vggt.models.g3t import G3T
        from vggt_long.base_models.base_model import G3TAdapter
        from vggt_long.g3t_long import G3T_Long
        from vggt_long.loop_utils.config_utils import load_config
        from vggt_long.loop_utils import sim3utils
    except ImportError as exc:
        raise ImportError(
            "G3T-Long dependencies are unavailable. Install the official G3T-Long "
            "dependencies and set G3T_REPO to the local checkout path."
        ) from exc
    return G3TLongDependencies(
        np=np,
        torch=torch,
        g3t_cls=G3T,
        g3t_adapter_cls=G3TAdapter,
        g3t_long_cls=G3T_Long,
        load_config=load_config,
        sim3utils=sim3utils,
    )


def _load_official_g3t_long_config(deps: G3TLongDependencies, repo_path: Path, config_path: Path) -> dict[str, Any]:
    if not config_path.is_absolute():
        config_path = (Path.cwd() / config_path).resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"G3T-Long config does not exist: {config_path}")
    cwd = Path.cwd()
    try:
        os.chdir(repo_path)
        return deps.load_config(str(config_path))
    finally:
        os.chdir(cwd)


def _configure_official_g3t_long_config(
    official_config: dict[str, Any],
    config: G3TLongConfig,
    repo_path: Path,
) -> None:
    official_config["Weights"]["model"] = "G3T"
    official_config["Weights"]["G3T"] = config.model_path
    for weight_name in ("SALAD", "DNIO", "DBoW"):
        weight_path = Path(official_config["Weights"][weight_name])
        if not weight_path.is_absolute():
            official_config["Weights"][weight_name] = str((repo_path / weight_path).resolve())
    official_config["Model"]["chunk_size"] = config.chunk_size
    official_config["Model"]["overlap"] = config.overlap
    official_config["Model"]["loop_chunk_size"] = config.loop_chunk_size
    official_config["Model"]["loop_enable"] = bool(config.loop_enable)
    official_config["Model"]["model_type"] = f"g3t_{config.points_source}"
    official_config["Model"]["delete_temp_files"] = not config.keep_cache
    official_config["Model"]["calib"] = False
    official_config["Model"].setdefault("Pointcloud_Save", {})["conf_threshold_coef"] = config.conf_thresh_multiplier_for_viz


def _validate_g3t_long_loop_runtime(official_config: dict[str, Any]) -> None:
    if not official_config["Model"]["loop_enable"]:
        return

    use_dbow = bool(official_config["Model"].get("useDBoW", False))
    required_weights = ("DBoW",) if use_dbow else ("SALAD", "DNIO")
    missing = [
        f"{name}={official_config['Weights'].get(name)}"
        for name in required_weights
        if not Path(official_config["Weights"].get(name, "")).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "G3T-Long loop closure weights are missing: " + ", ".join(missing)
        )

    if not use_dbow:
        try:
            import faiss  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "G3T-Long SALAD loop closure requires faiss. Install a faiss-cpu "
                "or faiss-gpu build compatible with the current NumPy environment."
            ) from exc


def _patch_g3t_long_adapter_load(deps: G3TLongDependencies) -> None:
    def load(self: Any) -> None:
        path = self.config["Weights"]["G3T"]
        if path is None:
            model = deps.g3t_cls.from_pretrained("thatbrguy/g3t")
        else:
            model_path = Path(path)
            if model_path.is_dir():
                model = deps.g3t_cls.from_pretrained(str(model_path))
            elif model_path.suffix == ".safetensors":
                from safetensors.torch import load_file
                model = deps.g3t_cls(enable_point=True, enable_depth=True, enable_gravity_camera_heads=True)
                model.load_state_dict(load_file(str(model_path), device="cpu"), strict=False)
            else:
                model = deps.g3t_cls(enable_point=True, enable_depth=True, enable_gravity_camera_heads=True)
                checkpoint = deps.torch.load(str(model_path), map_location="cpu")
                state = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
                model.load_state_dict(state, strict=False)
        model.eval()
        self.model = model.to(self.device)
    deps.g3t_adapter_cls.load = load


def _collect_g3t_long_dense_outputs(g3t_long_obj: Any, num_frames: int, np: Any) -> tuple[Any, Any]:
    point_maps: list[Any | None] = [None] * num_frames
    point_confs: list[Any | None] = [None] * num_frames
    for chunk_idx, (start, end) in enumerate(g3t_long_obj.chunk_indices):
        chunk_path = Path(g3t_long_obj.result_aligned_dir) / f"chunk_{chunk_idx}.npy"
        if not chunk_path.exists():
            chunk_path = Path(g3t_long_obj.result_unaligned_dir) / f"chunk_{chunk_idx}.npy"
        chunk = np.load(chunk_path, allow_pickle=True).item()
        points = chunk["world_points"]
        conf = chunk["world_points_conf"]
        offset = 0 if chunk_idx == 0 else min(g3t_long_obj.overlap, end - start)
        for local_idx in range(offset, end - start):
            global_idx = start + local_idx
            if global_idx >= num_frames:
                continue
            point_maps[global_idx] = points[local_idx]
            point_confs[global_idx] = conf[local_idx]
    missing = [idx for idx, item in enumerate(point_maps) if item is None]
    if missing:
        raise RuntimeError(f"G3T-Long did not produce dense point maps for frame indices: {missing[:10]}")
    return np.stack(point_maps, axis=0), np.stack(point_confs, axis=0)


def _save_g3t_long_outputs(
    output_dir: Path,
    config: G3TLongConfig,
    point_map: Any,
    point_conf: Any,
    intrinsic: Any,
    camera_pose: Any,
    w2g: Any,
    c2g: Any,
    g3t_long_obj: Any,
    deps: G3TLongDependencies,
) -> dict[str, Path]:
    point_map, camera_pose, w2g, frame_alignment = _canonicalize_g3t_first_view_forward(
        point_map=point_map,
        camera_pose=camera_pose,
        w2g=w2g,
        np=deps.np,
    )
    _validate_point_outputs(point_map=point_map, point_conf=point_conf)
    depth = deps.np.full(point_conf.shape + (1,), deps.np.nan, dtype=point_map.dtype)
    paths = {
        "camera_pose": output_dir / "camera_pose.npy",
        "depth": output_dir / "depth.npy",
        "point_map": output_dir / "point_map.npy",
        "point_conf": output_dir / "point_conf.npy",
        "intrinsic": output_dir / "intrinsic.npy",
        "w2g": output_dir / "w2g.npy",
        "c2g": output_dir / "c2g.npy",
        "metadata": output_dir / "g3t_long_metadata.json",
        "pointcloud": output_dir / "pointcloud.ply",
    }
    deps.np.save(paths["camera_pose"], camera_pose)
    deps.np.save(paths["depth"], depth)
    deps.np.save(paths["point_map"], point_map)
    deps.np.save(paths["point_conf"], point_conf)
    deps.np.save(paths["intrinsic"], intrinsic)
    deps.np.save(paths["w2g"], w2g)
    deps.np.save(paths["c2g"], c2g)
    pointcloud_files = sorted(Path(g3t_long_obj.pcd_dir).glob("*.ply"))
    if pointcloud_files:
        deps.sim3utils.merge_ply_files(g3t_long_obj.pcd_dir, str(paths["pointcloud"]))
        _transform_ply_coordinate_frame(
            pointcloud_path=paths["pointcloud"],
            old_from_new_rotation=deps.np.asarray(frame_alignment["old_from_new_rotation"]),
            np=deps.np,
        )
    else:
        LOGGER.info("No G3T-Long pointcloud shards found under %s; skipping pointcloud.ply export", g3t_long_obj.pcd_dir)
    metadata = {
        "geometry_backend": "g3t_long",
        "coordinate_system": "g3t_long_gravity_first_view_forward",
        "model_path": config.model_path,
        "repo_path": config.repo_path,
        "config_path": config.config_path,
        "points_source": config.points_source,
        "chunk_size": config.chunk_size,
        "overlap": config.overlap,
        "loop_enable": config.loop_enable,
        "first_view_alignment": frame_alignment,
        "axes": {"+x": "first-frame right", "+y": "gravity/down", "+z": "first-frame forward"},
        "chunk_indices": [list(item) for item in g3t_long_obj.chunk_indices],
        "cache_dir": str(g3t_long_obj.cache_dir),
        "shapes": {
            "camera_pose": list(camera_pose.shape),
            "point_map": list(point_map.shape),
            "point_conf": list(point_conf.shape),
            "intrinsic": list(intrinsic.shape),
            "w2g": list(w2g.shape),
            "c2g": list(c2g.shape),
        },
        "notes": (
            "point_map.npy is reconstructed from aligned G3T-Long chunks and yaw-canonicalized "
            "so the first camera's horizontal viewing direction is +Z."
        ),
    }
    with paths["metadata"].open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
    return paths


def _release_cuda_memory(deps: G3TDependencies, device: str) -> None:
    gc.collect()
    if device == "cuda" and deps.torch.cuda.is_available():
        deps.torch.cuda.empty_cache()
        deps.torch.cuda.ipc_collect()
        LOGGER.info("Released G3T CUDA cache")


def _collect_frame_paths(frame_dir: Path) -> list[Path]:
    if not frame_dir.exists():
        raise FileNotFoundError(f"Frame directory does not exist: {frame_dir}")
    if not frame_dir.is_dir():
        raise FileNotFoundError(f"Frame path is not a directory: {frame_dir}")

    frame_paths = [path for path in frame_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES]
    frame_paths.sort(key=_extract_frame_index)
    if not frame_paths:
        raise FileNotFoundError(f"No image frames found in: {frame_dir}")
    return frame_paths


def _extract_frame_index(frame_path: Path) -> int:
    stem = frame_path.stem
    if stem.isdigit():
        return int(stem)
    if stem.startswith("frame_") and stem.removeprefix("frame_").isdigit():
        return int(stem.removeprefix("frame_"))
    raise ValueError(
        "Frame names must be numeric, such as 0.jpg, or use this project's "
        f"frame_000000.jpg format: {frame_path.name}"
    )


def _canonicalize_g3t_first_view_forward(
    point_map: Any,
    camera_pose: Any,
    w2g: Any,
    np: Any,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Keep G3T's +Y gravity axis and rotate yaw so first-camera forward is +Z."""

    point_map = np.asarray(point_map)
    camera_pose = np.asarray(camera_pose)
    w2g = np.asarray(w2g)
    if camera_pose.ndim != 3 or camera_pose.shape[0] < 1 or camera_pose.shape[1:] not in {(3, 4), (4, 4)}:
        raise ValueError(f"camera_pose must have shape [N,3,4] or [N,4,4], got {camera_pose.shape}")

    first_rotation = camera_pose[0, :3, :3]
    camera_forward = first_rotation.T @ np.asarray([0.0, 0.0, 1.0])
    horizontal_forward = camera_forward.copy()
    horizontal_forward[1] = 0.0
    norm = float(np.linalg.norm(horizontal_forward))
    if norm < 1e-8:
        camera_right = first_rotation.T @ np.asarray([1.0, 0.0, 0.0])
        camera_right[1] = 0.0
        right_norm = float(np.linalg.norm(camera_right))
        if right_norm < 1e-8:
            raise ValueError("Cannot determine first-camera horizontal viewing direction.")
        camera_right /= right_norm
        horizontal_forward = np.cross(camera_right, np.asarray([0.0, 1.0, 0.0]))
    else:
        horizontal_forward /= norm

    gravity_down = np.asarray([0.0, 1.0, 0.0])
    first_view_right = np.cross(gravity_down, horizontal_forward)
    first_view_right /= np.linalg.norm(first_view_right)
    old_from_new = np.stack([first_view_right, gravity_down, horizontal_forward], axis=1)

    transformed_points = np.matmul(point_map, old_from_new).astype(point_map.dtype, copy=False)
    homogeneous = np.eye(4, dtype=camera_pose.dtype)
    homogeneous[:3, :3] = old_from_new
    transformed_camera_pose = np.matmul(camera_pose, homogeneous).astype(camera_pose.dtype, copy=False)
    transformed_w2g = np.matmul(w2g, homogeneous).astype(w2g.dtype, copy=False)

    report = {
        "method": "first_camera_opencv_forward_projected_to_xz",
        "camera_forward_before": [float(value) for value in camera_forward],
        "horizontal_forward_before": [float(value) for value in horizontal_forward],
        "old_from_new_rotation": old_from_new.tolist(),
        "target_forward_axis": "+z",
        "gravity_axis": "+y",
    }
    return transformed_points, transformed_camera_pose, transformed_w2g, report


def _transform_ply_coordinate_frame(pointcloud_path: Path, old_from_new_rotation: Any, np: Any) -> None:
    """Apply the same world-frame rotation to the optional merged PLY export."""

    try:
        import trimesh

        geometry = trimesh.load(str(pointcloud_path), process=False)
        transform = np.eye(4)
        transform[:3, :3] = old_from_new_rotation.T
        geometry.apply_transform(transform)
        geometry.export(str(pointcloud_path))
    except Exception:
        LOGGER.exception("Failed to canonicalize optional G3T-Long pointcloud.ply")
        raise


def _validate_point_outputs(point_map: Any, point_conf: Any) -> None:
    point_map_shape = getattr(point_map, "shape", None)
    point_conf_shape = getattr(point_conf, "shape", None)
    if point_map_shape is None:
        raise ValueError("point_map must expose a shape.")
    if point_conf_shape is None:
        raise ValueError("point_conf must expose a shape.")
    if len(point_map_shape) != 4 or point_map_shape[-1] != 3:
        raise ValueError(f"point_map must have shape [N,H,W,3], got {tuple(point_map_shape)}")
    if len(point_conf_shape) != 3:
        raise ValueError(f"point_conf must have shape [N,H,W], got {tuple(point_conf_shape)}")
    if tuple(point_map_shape[:3]) != tuple(point_conf_shape):
        raise ValueError(
            "point_map and point_conf must share [N,H,W] dimensions, got "
            f"{tuple(point_map_shape)} and {tuple(point_conf_shape)}"
        )


def _configure_file_logging(log_path: Path) -> None:
    LOGGER.setLevel(logging.INFO)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_log_path = str(log_path.resolve())

    for handler in LOGGER.handlers:
        if isinstance(handler, logging.FileHandler) and handler.baseFilename == resolved_log_path:
            return

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    LOGGER.addHandler(file_handler)
