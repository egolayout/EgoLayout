from __future__ import annotations

import json
import math
import unittest
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from egolayout.annotation import open_vocab_tagger as tagger


class OpenVocabTaggerTest(unittest.TestCase):
    def test_resolve_tagger_image_paths_reads_unquoted_list_column(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_dir = root / "images"
            image_dir.mkdir()
            first = image_dir / "a.jpg"
            second = image_dir / "b.jpg"
            first.write_bytes(b"jpg")
            second.write_bytes(b"jpg")
            csv_path = root / "video_2_multi-view-frames.csv"
            csv_path.write_text(
                f'my_room.mp4,["{first}","{second}"]\n',
                encoding="utf-8",
            )

            result = tagger.resolve_tagger_image_paths(
                csv_path=csv_path,
                video_path=Path("data/raw_video/my_room.mp4"),
            )

            self.assertEqual(result, [first, second])

    def test_unscored_prompt_keeps_exact_labels_without_semantic_filtering(self) -> None:
        result = tagger.build_prompt_from_tag_outputs(
            [
                "chair | gray | table | living room",
                "table | sofa | wall",
                "chair | sofa | floor",
            ],
            max_tags=3,
            min_count=1,
        )

        self.assertEqual(result["labels"], ["chair", "table", "sofa"])
        self.assertEqual(result["text_prompt"], "chair. table. sofa.")
        self.assertEqual(result["tag_counts"]["gray"], 1)
        self.assertEqual(result["tag_counts"]["living room"], 1)

    def test_scored_prompt_filters_by_confidence_without_alias_merging(self) -> None:
        result = tagger.build_prompt_from_scored_outputs(
            [
                [
                    {"label": "Office Chair", "confidence": 0.90},
                    {"label": "office_chair", "confidence": 0.88},
                    {"label": "chair", "confidence": 0.85},
                    {"label": "gray", "confidence": 0.70},
                ],
                [
                    {"label": "office chair", "confidence": 0.80},
                    {"label": "chair", "confidence": 0.60},
                    {"label": "gray", "confidence": 0.95},
                ],
            ],
            max_tags=4,
            min_count=2,
            min_confidence=0.75,
        )

        self.assertEqual(result["labels"], ["office chair"])
        self.assertEqual(result["tag_counts"], {"office chair": 2, "chair": 1, "gray": 1})
        self.assertAlmostEqual(
            result["tag_confidences"]["office chair"]["mean_confidence"],
            0.85,
        )
        self.assertEqual(result["per_image_tags"][0], ["office chair", "chair"])

    def test_missing_csv_video_uniformly_samples_stage1_frames(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            frame_dir = root / "frames"
            frame_dir.mkdir()
            paths = []
            for index in range(5):
                path = frame_dir / f"frame_{index:06d}.jpg"
                path.write_bytes(b"jpg")
                paths.append(path)
            csv_path = root / "views.csv"
            csv_path.write_text('another.mp4,["unused.jpg"]\n', encoding="utf-8")

            selected, source = tagger.select_tagger_image_paths(
                csv_path=csv_path,
                video_path="new_video.mp4",
                frame_dir=frame_dir,
                num_frames=3,
            )

            self.assertEqual(source, "stage1_uniform")
            self.assertEqual(selected, [paths[0], paths[2], paths[4]])

    def test_ram_logits_are_exposed_as_sigmoid_scores(self) -> None:
        import torch

        model = SimpleNamespace(
            fc=torch.nn.Identity(),
            tag_list=["first", "second"],
            delete_tag_index=[],
        )

        def inference_ram(_tensor, active_model):
            active_model.fc(torch.tensor([[[0.0], [math.log(4.0)]]]))
            return "second", ""

        deps = SimpleNamespace(torch=torch, inference_ram=inference_ram)
        _, _, scored = tagger._infer_ram_with_scores(
            tensor=None,
            model=model,
            deps=deps,
        )

        self.assertAlmostEqual(scored[0]["confidence"], 0.5)
        self.assertAlmostEqual(scored[1]["confidence"], 0.8)

    def test_run_auto_text_prompt_writes_payload(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "frame.jpg"
            image_path.write_bytes(b"jpg")
            model_path = root / "ram_plus.pth"
            model_path.write_bytes(b"checkpoint")
            csv_path = root / "video_2_multi-view-frames.csv"
            csv_path.write_text(f'my_room.mp4,["{image_path}"]\n', encoding="utf-8")
            output_dir = root / "tagger"

            with patch.object(
                tagger,
                "_run_ram_plus_on_images",
                return_value={
                    "text_prompt": "chair. table.",
                    "labels": ["chair", "table"],
                    "tag_counts": {"chair": 1, "table": 1},
                    "per_image_tags": [["chair", "table"]],
                    "raw_tag_outputs": ["chair | table"],
                    "raw_chinese_tag_outputs": [""],
                },
            ), patch.object(tagger, "_load_ram_plus_dependencies", return_value=object()):
                payload = tagger.run_auto_text_prompt(
                    video_path="my_room.mp4",
                    csv_path=csv_path,
                    output_dir=output_dir,
                    model_path=model_path,
                    repo_path=root / "missing_repo",
                )

            self.assertEqual(payload["text_prompt"], "chair. table.")
            saved = json.loads((output_dir / "auto_text_prompt.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["labels"], ["chair", "table"])
            self.assertEqual(saved["image_paths"], [str(image_path)])
            self.assertEqual(saved["filter_version"], tagger.TAG_FILTER_VERSION)
            self.assertEqual(saved["parameters"]["max_tags"], tagger.DEFAULT_MAX_TAGS)


if __name__ == "__main__":
    unittest.main()
