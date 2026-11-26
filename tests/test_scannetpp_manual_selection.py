from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from egolayout.benchmark.scannetpp_manual_selection import build_incremental_package


class ScanNetppManualSelectionTest(unittest.TestCase):
    def test_packages_only_scenes_not_already_in_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate_root = root / "candidates"
            output_root = root / "packages"
            template = root / "template.html"
            template.write_text("<!doctype html><title>offline</title>", encoding="utf-8")
            self._write_scene(candidate_root, "scene_a")
            self._write_scene(candidate_root, "scene_b")

            first = build_incremental_package(
                candidate_root=candidate_root,
                output_root=output_root,
                template_path=template,
                max_scenes=1,
            )
            self.assertEqual(first["status"], "complete")
            self.assertEqual(first["scene_ids"], ["scene_a"])
            archive_path = Path(first["archive"])
            with zipfile.ZipFile(archive_path) as archive:
                names = set(archive.namelist())
                self.assertIn("index.html", names)
                self.assertIn("assets/scenes.js", names)
                self.assertIn("metadata/scenes.json", names)
                self.assertIn("images/scene_a/scene_a-view1.jpg", names)
                self.assertIn("images/scene_a/scene_a-candidate.jpg", names)

            second = build_incremental_package(
                candidate_root=candidate_root,
                output_root=output_root,
                template_path=template,
                max_scenes=1,
                dry_run=True,
            )
            self.assertEqual(second["previously_packaged"], 1)
            self.assertEqual(second["scene_ids"], ["scene_b"])

    @staticmethod
    def _write_scene(candidate_root: Path, scene_id: str) -> None:
        scene_dir = candidate_root / "scenes" / scene_id
        manifest_dir = candidate_root / "manifests"
        scene_dir.mkdir(parents=True, exist_ok=True)
        manifest_dir.mkdir(parents=True, exist_ok=True)
        view1_name = f"{scene_id}-view1.jpg"
        candidate_name = f"{scene_id}-candidate.jpg"
        (scene_dir / view1_name).write_bytes(b"\xff\xd8\xff\xd9")
        (scene_dir / candidate_name).write_bytes(b"\xff\xd8\xff\xd9")
        camera_common = {
            "intrinsic": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            "transform_matrix": [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ],
            "output_size": [16, 12],
        }
        payload = {
            "version": 2,
            "scene_count": 1,
            "image_count": 2,
            "scenes": [
                {
                    "scene_id": scene_id,
                    "anchor": {
                        **camera_common,
                        "role": "anchor",
                        "frame_index": 0,
                        "output_file": view1_name,
                    },
                    "actual_candidate_count": 1,
                    "candidates": [
                        {
                            **camera_common,
                            "role": "candidate",
                            "rank": 1,
                            "frame_index": 12,
                            "output_file": candidate_name,
                        }
                    ],
                }
            ],
        }
        (manifest_dir / f"{scene_id}.json").write_text(
            json.dumps(payload),
            encoding="utf-8",
        )


if __name__ == "__main__":
    unittest.main()
