from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from egolayout.evaluation.open_weights.evaluate import run_local_evaluation
from egolayout.evaluation.metrics import score_run


class FakeAdapter:
    def __init__(self) -> None:
        self.calls = 0

    def run(self, **kwargs):
        self.calls += 1
        return {
            "raw_text": (
                "{'objects': [{'name': 'chair', 'views': '1, 2', "
                "'position': [0, 1, 2], 'size': [1, 2, 3], "
                "'orientation': [1, 0, 0]}]}"
            ),
            "input_adaptation": {
                "mode": "fake_multi_image",
                "num_rgb_images": len(kwargs["image_paths"]),
            },
        }


class LocalEvaluationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.run_dir = self.root / "run"
        self.gt_dir = self.root / "ground_truth"
        self.images = []
        for index in range(2):
            path = self.root / f"view_{index}.jpg"
            path.write_bytes(f"fake-image-{index}".encode("ascii"))
            self.images.append(path)

        scene = {
            "scene_id": "scene_a",
            "source": "ego4d",
            "images": [
                {
                    "path": str(path),
                    "name": path.name,
                    "size_bytes": path.stat().st_size,
                    "mtime_ns": path.stat().st_mtime_ns,
                }
                for path in self.images
            ],
        }
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(
            json.dumps({"version": 1, "scenes": [scene]}),
            encoding="utf-8",
        )
        gt_path = self.gt_dir / "ego4d" / "scene_a.json"
        gt_path.parent.mkdir(parents=True)
        target = {
            "id": "o1",
            "label": "chair",
            "observed_in": [1, 2],
            "position_code": {"x": 0, "y": 1, "z": 2},
            "size_code": {"w": 1, "h": 2, "d": 3},
            "heading_code": {"x": 1, "y": 0, "z": 0},
        }
        gt_path.write_text(
            json.dumps(
                {
                    "version": 6,
                    "scene_id": "scene_a",
                    "source": "ego4d",
                    "num_views": 2,
                    "evaluation_status": "evaluable",
                    "evaluation_query": {
                        "objects": [
                            {
                                "id": "o1",
                                "label": "chair",
                                "candidate_all_target_ids": ["o1"],
                            }
                        ]
                    },
                    "target": {"objects": [target]},
                    "all_target": {"objects": [target]},
                }
            ),
            encoding="utf-8",
        )
        self.prompt = self.root / "prompt.md"
        fence = chr(96) * 3
        self.prompt.write_text(
            f"## System Prompt\n{fence}text\nSystem\n{fence}\n\n"
            f"## User Prompt\n{fence}text\nTargets:\n"
            f"{{{{TARGET_OBJECTS}}}}\n{fence}\n",
            encoding="utf-8",
        )
        self.registry = self.root / "registry.json"
        self.registry.write_text(
            json.dumps(
                {
                    "fake_model": {
                        "display_name": "Fake",
                        "model_id": "fake/model",
                        "revision": "revision-a",
                        "model_path": str(self.root / "unused-model"),
                        "adapter": "fake.adapter",
                    }
                }
            ),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def run_evaluation(self, adapter: FakeAdapter, **kwargs):
        return run_local_evaluation(
            manifest_path=self.manifest,
            run_dir=self.run_dir,
            ground_truth_dir=self.gt_dir,
            model_key="fake_model",
            prompt_path=self.prompt,
            registry_path=self.registry,
            adapter_override=adapter,
            **kwargs,
        )

    def test_local_results_are_task_eva_compatible_and_resumable(self) -> None:
        adapter = FakeAdapter()
        first = self.run_evaluation(adapter)
        self.assertEqual(first["counts"]["complete"], 1)
        self.assertEqual(adapter.calls, 1)

        response_path = (
            self.run_dir / "responses" / "ego4d" / "scene_a.json"
        )
        response = json.loads(response_path.read_text(encoding="utf-8"))
        self.assertEqual(response["request_status"], "complete")
        self.assertEqual(
            response["parsed_output"]["objects"][0]["position_code"],
            {"x": 0, "y": 1, "z": 2},
        )
        self.assertEqual(response["parsing"]["extraction"], "python_literal")
        self.assertEqual(
            response["input_adaptation"]["num_rgb_images"], 2
        )

        second = self.run_evaluation(adapter)
        self.assertEqual(second["counts"]["reused"], 1)
        self.assertEqual(second["counts"]["pending"], 0)
        self.assertEqual(adapter.calls, 1)

        metrics = score_run(self.manifest, self.run_dir, self.gt_dir)
        all_metrics = metrics["aggregate"]["all"]
        self.assertEqual(
            all_metrics["object_visibility"]["mean_view_iou"], 1.0
        )
        self.assertEqual(all_metrics["position"]["axis_accuracy"], 1.0)
        self.assertEqual(all_metrics["size"]["axis_accuracy"], 1.0)

    def test_run_identity_rejects_generation_changes(self) -> None:
        adapter = FakeAdapter()
        self.run_evaluation(adapter, max_new_tokens=32)
        with self.assertRaisesRegex(ValueError, "generation changed"):
            self.run_evaluation(adapter, max_new_tokens=64)


if __name__ == "__main__":
    unittest.main()
