from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from egolayout.annotation.track_consolidation import consolidate_tracks_3d

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None


class TrackConsolidationTest(unittest.TestCase):
    @unittest.skipIf(cv2 is None or np is None, "numpy and cv2 are required")
    def test_merges_temporal_fragments_but_keeps_covisible_instance(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            frame_dir = root / "frames"
            sam_dir = root / "sam31"
            mask_dir = sam_dir / "masks"
            geometry_dir = root / "geometry"
            frame_dir.mkdir()
            mask_dir.mkdir(parents=True)
            geometry_dir.mkdir()

            for index in range(4):
                image = np.zeros((8, 8, 3), dtype=np.uint8)
                image[:, :, 2] = 180
                cv2.imwrite(str(frame_dir / f"frame_{index * 5:06d}.jpg"), image)

            rows, columns = np.indices((8, 8))
            point_map = np.zeros((4, 8, 8, 3), dtype=np.float32)
            point_map[:, :, :, 0] = np.where(columns < 4, columns * 0.01, 2.0 + columns * 0.01)
            point_map[:, :, :, 1] = rows * 0.01
            point_map[:, :, :, 2] = columns * 0.01
            point_conf = np.ones((4, 8, 8), dtype=np.float32)
            point_map_path = geometry_dir / "point_map.npy"
            point_conf_path = geometry_dir / "point_conf.npy"
            np.save(point_map_path, point_map)
            np.save(point_conf_path, point_conf)

            def write_mask(name: str, x0: int, x1: int) -> str:
                mask = np.zeros((8, 8), dtype=np.uint8)
                mask[2:6, x0:x1] = 255
                path = mask_dir / name
                cv2.imwrite(str(path), mask)
                return str(path.relative_to(sam_dir))

            tracks = {
                "tracks": [
                    {
                        "track_id": 1,
                        "label": "chair",
                        "frames": [
                            {
                                "frame_index": 0,
                                "mask_path": write_mask("track_1.png", 0, 3),
                                "score": 0.9,
                            }
                        ],
                    },
                    {
                        "track_id": 2,
                        "label": "chair",
                        "frames": [
                            {
                                "frame_index": 2,
                                "mask_path": write_mask("track_2.png", 0, 3),
                                "score": 0.8,
                            }
                        ],
                    },
                    {
                        "track_id": 3,
                        "label": "chair",
                        "frames": [
                            {
                                "frame_index": 0,
                                "mask_path": write_mask("track_3.png", 5, 8),
                                "score": 0.95,
                            }
                        ],
                    },
                ]
            }
            tracks_json = sam_dir / "tracks_raw.json"
            tracks_json.write_text(json.dumps(tracks), encoding="utf-8")

            result = consolidate_tracks_3d(
                tracks_json_path=tracks_json,
                point_map_path=point_map_path,
                point_conf_path=point_conf_path,
                frame_dir=frame_dir,
                output_path=sam_dir / "tracks.json",
                debug_output_path=sam_dir / "track_consolidation_debug.json",
                mask_base_dir=sam_dir,
            )

            self.assertEqual([track["track_id"] for track in result["tracks"]], [1, 3])
            self.assertEqual(result["tracks"][0]["merged_from_track_ids"], [1, 2])
            self.assertEqual(
                [frame["frame_index"] for frame in result["tracks"][0]["frames"]],
                [0, 2],
            )
            debug = json.loads(
                (sam_dir / "track_consolidation_debug.json").read_text(encoding="utf-8")
            )
            self.assertEqual(debug["input_track_count"], 3)
            self.assertEqual(debug["output_track_count"], 2)


if __name__ == "__main__":
    unittest.main()
