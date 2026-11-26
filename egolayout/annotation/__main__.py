"""Recover object-centric 3D annotations from an RGB clip or a ScanNet++ scene."""

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path

from .extract_frames import extract_frames
from .g3t_wrapper import run_g3t_long
from .object_center import run_object_center
from .open_vocab_tagger import run_auto_text_prompt
from .orientation_estimator import run_orientation_estimation
from .sam31_wrapper import run_sam31
from .scannetpp_pipeline import run_scannetpp_pipeline
from .track_consolidation import consolidate_tracks_3d

LOG = logging.getLogger(__name__)


def atomic_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def signature(path):
    path = path.resolve()
    stat = path.stat()
    return [str(path), stat.st_size, stat.st_mtime_ns]


def annotate_video(args):
    from egolayout.benchmark.ego4d_dataset import select_multiview_frames

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    frames, geometry, views, tagger, tracks, orientation = (
        out / name for name in ("frames", "g3t_long", "multiview_images", "tagger", "sam31", "orientation")
    )
    points, confidence, poses = (
        geometry / name for name in ("point_map.npy", "point_conf.npy", "camera_pose.npy")
    )
    objects = out / "objects.json"
    oriented_objects = out / "objects_oriented.json"
    raw_tracks = tracks / "tracks_raw.json"
    merged_tracks = tracks / "tracks.json"

    state_path = out / "annotation-state.json"
    settings = {key: str(value.resolve()) if isinstance(value, Path) else value
                for key, value in vars(args).items() if key not in {"output_dir", "cuda_visible_devices"}}
    settings["video_path"] = signature(args.video_path)
    if args.sam31_prompt_boxes:
        settings["sam31_prompt_boxes"] = hashlib.sha256(args.sam31_prompt_boxes.read_bytes()).hexdigest()
    if args.tagger_images:
        settings["tagger_images"] = [signature(path) for path in args.tagger_images]
    settings["sam31_environment"] = {
        key: value for key, value in sorted(os.environ.items()) if key.startswith("SAM31_")
    }
    fingerprint = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    state = json.loads(state_path.read_text()) if state_path.is_file() else {"configuration": fingerprint, "completed": []}
    if state["configuration"] != fingerprint:
        raise ValueError("Annotation inputs changed. Use a new output directory.")
    if not state_path.is_file() and any(path.exists() for path in (frames, geometry, views, tracks, objects, oriented_objects)):
        raise ValueError("An existing annotation has no run state. Use a new output directory.")

    def stage(name, outputs, run):
        if name in state["completed"] and all(path.is_file() and path.stat().st_size for path in outputs):
            LOG.info("Reusing %s", name)
            return
        if name in state["completed"]:
            state["completed"] = state["completed"][:state["completed"].index(name)]
        atomic_json(state_path, state)
        LOG.info("Running %s", name)
        run()
        if not all(path.is_file() and path.stat().st_size for path in outputs):
            raise RuntimeError(f"{name} did not produce its expected output")
        state["completed"].append(name)
        atomic_json(state_path, state)

    stage("frames", [frames / "frame_meta.json"], lambda: extract_frames(
        args.video_path, frames, frame_stride=args.frame_stride, max_frames=args.max_frames or None
    ))
    stage("geometry", [points, confidence, poses], lambda: run_g3t_long(
        frame_dir=frames, output_dir=geometry, model_path=args.g3t_model, repo_path=args.g3t_repo,
        config_path=args.g3t_config, chunk_size=50, overlap=5, loop_enable=True
    ))
    selection = views / "selection.json"
    stage("views", [selection], lambda: select_multiview_frames(frames, poses, views, count=3))
    image_paths = [views / row["output_file"] for row in json.loads(selection.read_text())]
    if len(image_paths) != 3 or not all(path.is_file() for path in image_paths):
        raise ValueError("The clip must yield at least three sampled, registered frames.")

    prompt_path = tagger / "auto_text_prompt.json"
    stage("categories", [prompt_path], lambda: run_auto_text_prompt(
        video_path=args.video_path, output_dir=tagger, model_path=args.tagger_model,
        repo_path=args.tagger_repo, max_tags=12, min_confidence=0.8, seed_prompt=args.text_prompt,
        image_paths=args.tagger_images or image_paths,
    ))
    prompt = json.loads(prompt_path.read_text(encoding="utf-8"))

    def track():
        run_sam31(frame_dir=frames, text_prompt=prompt["text_prompt"], output_dir=tracks,
                  model_path=args.sam31_model_path, native_frame_stride=2,
                  prompt_boxes_path=args.sam31_prompt_boxes)
        (tracks / "tracks.json").replace(raw_tracks)

    stage("tracking", [raw_tracks], track)
    stage("track refinement", [merged_tracks], lambda: consolidate_tracks_3d(
        tracks_json_path=raw_tracks, point_map_path=points, point_conf_path=confidence,
        frame_dir=frames, output_path=merged_tracks, mask_base_dir=tracks,
        debug_output_path=tracks / "track_consolidation_debug.json", min_point_conf=0.0,
    ))

    def recover_attributes():
        label_confidences = {label: scores["mean_confidence"]
                             for label, scores in prompt["tag_confidences"].items()
                             if label in prompt["labels"]}
        result = run_object_center(
            tracks_json_path=merged_tracks, point_map_path=points, point_conf_path=confidence,
            output_path=objects, debug_output_path=out / "object_center_debug.json", mask_base_dir=tracks,
            min_mask_area=100, min_point_conf=0.0, min_track_frames=5, short_track_min_score=0.75,
            short_track_min_points=1000, outlier_mad_scale=10.0, label_confidences=label_confidences,
        )
        result["coordinate_system"] = "g3t_long_gravity_first_view_forward"
        result["geometry_backend"] = "g3t_long"
        metadata_path = geometry / "g3t_long_metadata.json"
        result["geometry_metadata"] = str(metadata_path)
        atomic_json(objects, result)

    stage("attributes", [objects], recover_attributes)
    stage("headings", [oriented_objects], lambda: run_orientation_estimation(
        objects_json_path=objects, tracks_json_path=merged_tracks, frame_dir=frames,
        mask_base_dir=tracks, camera_pose_path=poses, output_path=oriented_objects,
        debug_output_path=orientation / "orientation_debug.json", crop_output_dir=orientation / "crops",
        cache_output_dir=orientation / "cache", repo_path=args.orient_anything_repo,
        model_path=args.orient_anything_model, max_frames_per_object=1, crop_padding=0.25, front_axis="+x",
    ))
    return oriented_objects


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video-path", "--video_path", type=Path)
    source.add_argument("--scannetpp-scene-dir", type=Path)
    parser.add_argument("--output-dir", "--output_dir", type=Path, required=True)
    parser.add_argument("--cuda-visible-devices", default=None)
    parser.add_argument("--frame-stride", type=int, default=5)
    parser.add_argument("--max-frames", type=int, default=96, help="Use 0 for no cap")
    parser.add_argument("--g3t-repo", type=Path, default=Path("third_party/g3t"))
    parser.add_argument("--g3t-model", type=Path, default=Path("checkpoints/g3t"))
    parser.add_argument("--g3t-config", type=Path)
    parser.add_argument("--tagger-repo", type=Path, default=Path("third_party/recognize-anything"))
    parser.add_argument("--tagger-model", type=Path, default=Path("checkpoints/RAM++/ram_plus_swin_large_14m.pth"))
    parser.add_argument("--tagger-images", type=Path, nargs="+", help="Reviewed RGB views for RAM++")
    parser.add_argument("--text-prompt", default="", help="Optional source category annotation")
    parser.add_argument("--sam3-repo", type=Path, default=Path("third_party/sam3"))
    parser.add_argument("--sam31-model-path", type=Path, default=Path("checkpoints/SAM3.1"))
    parser.add_argument("--sam31-prompt-boxes", type=Path, help="Optional EgoTracks seed boxes")
    parser.add_argument("--orient-anything-repo", type=Path, default=Path("third_party/Orient-Anything-V2"))
    parser.add_argument("--orient-anything-model", type=Path, default=Path("checkpoints/Orient-Anything-V2"))
    parser.add_argument("--scannetpp-instance-classes", type=Path)
    parser.add_argument("--scannetpp-label-policy", choices=("official_instances", "all"), default="official_instances")
    parser.add_argument("--scannetpp-min-instance-vertices", type=int, default=20)
    parser.add_argument("--scannetpp-orientation-candidate-frames", type=int, default=64)
    parser.add_argument("--scannetpp-orientation-render-width", type=int, default=960)
    parser.add_argument("--scannetpp-orientation-min-mask-area", type=int, default=100)
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.cuda_visible_devices is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
    if args.scannetpp_scene_dir:
        run_scannetpp_pipeline(args)
    else:
        os.environ["SAM3_REPO"] = str(args.sam3_repo.resolve())
        os.environ.setdefault("SAM31_GROUNDING_BATCH_SIZE", "1")
        os.environ.setdefault("SAM31_POSTPROCESS_BATCH_SIZE", "1")
        if args.frame_stride < 1 or args.max_frames < 0:
            raise ValueError("Use a positive frame stride and a non-negative frame cap.")
        print(annotate_video(args))


if __name__ == "__main__":
    main()
