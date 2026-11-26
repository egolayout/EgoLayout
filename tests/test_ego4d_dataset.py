from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from egolayout.benchmark.ego4d_dataset import build_egotracks_subset_plan, write_scene_inputs


class Ego4DDatasetTest(unittest.TestCase):
    def test_builds_diverse_plan_and_normalized_sam_prompt(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            metadata_path = root / "ego4d.json"
            annotations_path = root / "egotracks_val.json"
            plan_path = root / "plan.jsonl"
            metadata_path.write_text(
                json.dumps({"videos": [
                    _metadata("video-a", 1, "cooking"),
                    _metadata("video-b", 1, "repair"),
                    _metadata("video-c", 2, "repair"),
                ]}), encoding="utf-8"
            )
            annotations_path.write_text(
                json.dumps({"videos": [
                    _annotation("video-a", "chair", 15),
                    _annotation("video-b", "drill", 20),
                    _annotation("video-c", "tool box", 16),
                ]}), encoding="utf-8"
            )

            plan = build_egotracks_subset_plan(
                annotations_path, metadata_path, plan_path, limit=3, min_track_boxes=12
            )

            self.assertEqual(len(plan), 2)
            self.assertEqual(len({item["diversity"]["participant_key"] for item in plan}), 2)
            scene = next(item for item in plan if item["official_label"] == "drill")
            self.assertEqual(scene["clip_start_sec"], 2.0)
            self.assertEqual(
                scene["official_track"]["first_box_normalized_xywh"],
                [0.1, 0.2, 0.2, 0.3],
            )

            paths = write_scene_inputs(scene, root / "staging")
            prompt = json.loads(paths["prompt_boxes"].read_text(encoding="utf-8"))
            self.assertEqual(prompt["prompts"]["drill"]["frame_index"], 0)
            self.assertEqual(prompt["prompts"]["drill"]["bounding_box_labels"], [1])


def _metadata(video_uid: str, participant: int, scenario: str) -> dict:
    return {
        "video_uid": video_uid,
        "duration_sec": 120.0,
        "scenarios": [scenario],
        "fb_participant_id": participant,
        "video_source": "test",
        "origin_video_id": video_uid,
        "s3_path": f"s3://bucket/{video_uid}",
        "video_metadata": {
            "fps": 30.0,
            "display_resolution_width": 1000,
            "display_resolution_height": 500,
        },
    }


def _annotation(video_uid: str, label: str, boxes: int) -> dict:
    track = [
        {
            "video_frame_number": 60 + index,
            "frame_number": index,
            "x": 100, "y": 100, "width": 200, "height": 150,
            "original_width": 1000, "original_height": 500,
        }
        for index in range(boxes)
    ]
    return {
        "video_uid": video_uid,
        "clips": [{
            "clip_uid": f"clip-{video_uid}",
            "clip_fps": 30.0,
            "annotation_complete": True,
            "annotations": [{"query_sets": {"0": {
                "is_valid": True, "errors": [], "object_title": label, "lt_track": track,
            }}}],
        }],
    }


if __name__ == "__main__":
    unittest.main()
