from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from egolayout.annotation import object_center

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None


class ObjectCenterTest(unittest.TestCase):
    def test_builds_sequential_mapping_for_strided_source_frames(self) -> None:
        tracks = [
            {
                "track_id": 1,
                "frames": [
                    {"frame_index": 0, "mask_path": "a.png"},
                    {"frame_index": 10, "mask_path": "b.png"},
                ],
            }
        ]

        mapping = object_center._build_frame_index_map(tracks, num_point_frames=2)

        self.assertEqual(mapping, {0: 0, 10: 1})

    @unittest.skipIf(np is None or cv2 is None, "numpy and cv2 are required")
    def test_estimates_object_center_with_median_filters(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            track_output = root / "grounded_sam2"
            vggt_output = root / "vggt"
            object_output = root / "objects"
            mask_dir = track_output / "masks" / "track_000001"
            mask_dir.mkdir(parents=True)
            vggt_output.mkdir()

            tracks = {
                "tracks": [
                    {
                        "track_id": 1,
                        "label": "chair",
                        "frames": [
                            {
                                "frame_index": 0,
                                "mask_path": "masks/track_000001/frame_000000.png",
                            },
                            {
                                "frame_index": 10,
                                "mask_path": "masks/track_000001/frame_000010.png",
                            },
                        ],
                    }
                ]
            }
            (track_output / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")

            point_map = np.zeros((2, 3, 3, 3), dtype=np.float32)
            point_conf = np.ones((2, 3, 3), dtype=np.float32)

            point_map[0, 0, 0] = [1.0, 1.0, 1.0]
            point_map[0, 0, 1] = [3.0, 3.0, 3.0]
            point_map[0, 0, 2] = [1000.0, 1000.0, 1000.0]

            point_map[1, 0, 0] = [5.0, 5.0, 5.0]
            point_map[1, 0, 1] = [7.0, 7.0, 7.0]
            point_map[1, 0, 2] = [50.0, 50.0, 50.0]
            point_conf[1, 0, 2] = 0.1
            point_map[1, 1, 0] = [float("nan"), 9.0, 9.0]

            mask_0 = np.zeros((3, 3), dtype=np.uint8)
            mask_0[0, 0:3] = 255
            mask_1 = np.zeros((3, 3), dtype=np.uint8)
            mask_1[0, 0:3] = 255
            mask_1[1, 0] = 255
            cv2.imwrite(str(mask_dir / "frame_000000.png"), mask_0)
            cv2.imwrite(str(mask_dir / "frame_000010.png"), mask_1)

            np.save(vggt_output / "point_map.npy", point_map)
            np.save(vggt_output / "point_conf.npy", point_conf)

            payload = object_center.run_object_center(
                tracks_json_path=track_output / "tracks.json",
                point_map_path=vggt_output / "point_map.npy",
                point_conf_path=vggt_output / "point_conf.npy",
                output_path=object_output / "objects.json",
                debug_output_path=object_output / "debug.json",
                min_mask_area=1,
                min_point_conf=0.5,
                outlier_mad_scale=10.0,
            )

            expected_object = {
                "track_id": 1,
                "label": "chair",
                "center_3d": [4.0, 4.0, 4.0],
                "bbox_3d": {
                    "aabb": {
                        "type": "robust_axis_aligned",
                        "min": [1.0, 1.0, 1.0],
                        "max": [7.0, 7.0, 7.0],
                        "center": [4.0, 4.0, 4.0],
                        "size": [6.0, 6.0, 6.0],
                        "num_points_used": 4,
                        "source_num_points": 4,
                        "radial_keep_percentile": 95.0,
                        "coordinate_percentile": [2.0, 98.0],
                        "min_points_for_robust_filter": 20,
                    }
                },
                "num_frames_used": 2,
                "num_points_used": 4,
                "confidence": 1.0,
                "mean_score": None,
                "median_point_conf": 1.0,
            }
            self.assertEqual(payload["objects"], [expected_object])
            self.assertEqual(payload["coordinate_system"], "first_camera_reference_frame")
            saved_payload = json.loads((object_output / "objects.json").read_text())
            self.assertEqual(saved_payload["objects"], [expected_object])
            debug_payload = json.loads((object_output / "debug.json").read_text())
            self.assertEqual(debug_payload["tracks"][0]["frames"][0]["num_valid_points"], 2)

    @unittest.skipIf(np is None or cv2 is None, "numpy and cv2 are required")
    def test_outputs_axis_aligned_bbox_from_filtered_track_points(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            tracks_json, point_map_path, point_conf_path = self._write_case(
                root=root,
                frame_indices=[0],
                point_values=[
                    [
                        [-1.0, 2.0, 3.0],
                        [4.0, -2.0, 8.0],
                        [2.0, 5.0, -1.0],
                    ]
                ],
            )

            payload = object_center.run_object_center(
                tracks_json_path=tracks_json,
                point_map_path=point_map_path,
                point_conf_path=point_conf_path,
                output_path=root / "objects.json",
                debug_output_path=root / "debug.json",
                min_mask_area=1,
                min_point_conf=0.0,
            )

            aabb = payload["objects"][0]["bbox_3d"]["aabb"]
            self.assertEqual(aabb["type"], "robust_axis_aligned")
            self.assertEqual(aabb["min"], [-1.0, -2.0, -1.0])
            self.assertEqual(aabb["max"], [4.0, 5.0, 8.0])
            self.assertEqual(aabb["center"], [1.5, 1.5, 3.5])
            self.assertEqual(aabb["size"], [5.0, 7.0, 9.0])
            self.assertEqual(aabb["num_points_used"], 3)
            self.assertEqual(aabb["source_num_points"], 3)

    @unittest.skipIf(np is None or cv2 is None, "numpy and cv2 are required")
    def test_robust_bbox_reduces_extreme_track_points(self) -> None:
        points = []
        for index in range(30):
            value = float(index % 10) / 10.0
            points.append([value, value, value])
        points.append([100.0, 100.0, 100.0])

        aabb = object_center._compute_axis_aligned_bbox(
            points=np.asarray(points, dtype=np.float32),
            np=np,
        )

        self.assertEqual(aabb["type"], "robust_axis_aligned")
        self.assertEqual(aabb["source_num_points"], 31)
        self.assertLess(aabb["num_points_used"], 31)
        self.assertLess(aabb["max"][0], 2.0)
        self.assertEqual(aabb["radial_keep_percentile"], 95.0)
        self.assertEqual(aabb["coordinate_percentile"], [2.0, 98.0])

    @unittest.skipIf(np is None or cv2 is None, "numpy and cv2 are required")
    def test_median_aggregation_correct(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            tracks_json, point_map_path, point_conf_path = self._write_case(
                root=root,
                frame_indices=[0, 10, 20],
                point_values=[
                    [[1.0, 1.0, 1.0]],
                    [[3.0, 3.0, 3.0]],
                    [[100.0, 100.0, 100.0]],
                ],
            )

            payload = object_center.run_object_center(
                tracks_json_path=tracks_json,
                point_map_path=point_map_path,
                point_conf_path=point_conf_path,
                output_path=root / "objects.json",
                debug_output_path=root / "debug.json",
                min_mask_area=1,
                min_point_conf=0.0,
            )

            self.assertEqual(payload["objects"][0]["center_3d"], [3.0, 3.0, 3.0])
            self.assertEqual(payload["objects"][0]["num_frames_used"], 3)
            self.assertEqual(payload["objects"][0]["num_points_used"], 3)

    @unittest.skipIf(np is None or cv2 is None, "numpy and cv2 are required")
    def test_filters_nan_and_inf_points(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            tracks_json, point_map_path, point_conf_path = self._write_case(
                root=root,
                frame_indices=[0],
                point_values=[
                    [
                        [1.0, 1.0, 1.0],
                        [float("nan"), 2.0, 2.0],
                        [float("inf"), 4.0, 4.0],
                        [3.0, 3.0, 3.0],
                    ]
                ],
            )

            payload = object_center.run_object_center(
                tracks_json_path=tracks_json,
                point_map_path=point_map_path,
                point_conf_path=point_conf_path,
                output_path=root / "objects.json",
                debug_output_path=root / "debug.json",
                min_mask_area=1,
                min_point_conf=0.0,
            )

            self.assertEqual(payload["objects"][0]["center_3d"], [2.0, 2.0, 2.0])
            self.assertEqual(payload["objects"][0]["num_points_used"], 2)

    @unittest.skipIf(np is None or cv2 is None, "numpy and cv2 are required")
    def test_confidence_is_normalized_within_each_label(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            track_output = root / "sam31"
            mask_dir = track_output / "masks"
            vggt_output = root / "vggt"
            mask_dir.mkdir(parents=True)
            vggt_output.mkdir()

            point_map = np.zeros((1, 3, 3, 3), dtype=np.float32)
            point_conf = np.ones((1, 3, 3), dtype=np.float32)
            for y in range(3):
                for x in range(3):
                    point_map[0, y, x] = [float(x), float(y), 1.0]

            small_mask = np.zeros((3, 3), dtype=np.uint8)
            small_mask[0, 0] = 255
            large_mask = np.zeros((3, 3), dtype=np.uint8)
            large_mask[1, 0:3] = 255
            large_mask[2, 0:3] = 255
            other_label_mask = np.zeros((3, 3), dtype=np.uint8)
            other_label_mask[0, 1] = 255
            cv2.imwrite(str(mask_dir / "small.png"), small_mask)
            cv2.imwrite(str(mask_dir / "large.png"), large_mask)
            cv2.imwrite(str(mask_dir / "other_label.png"), other_label_mask)

            tracks = {
                "tracks": [
                    {
                        "track_id": 1,
                        "label": "chair",
                        "frames": [{"frame_index": 0, "mask_path": "masks/small.png"}],
                    },
                    {
                        "track_id": 2,
                        "label": "chair",
                        "frames": [{"frame_index": 0, "mask_path": "masks/large.png"}],
                    },
                    {
                        "track_id": 3,
                        "label": "desk",
                        "frames": [{"frame_index": 0, "mask_path": "masks/other_label.png"}],
                    },
                ]
            }
            (track_output / "tracks.json").write_text(json.dumps(tracks), encoding="utf-8")
            np.save(vggt_output / "point_map.npy", point_map)
            np.save(vggt_output / "point_conf.npy", point_conf)

            payload = object_center.run_object_center(
                tracks_json_path=track_output / "tracks.json",
                point_map_path=vggt_output / "point_map.npy",
                point_conf_path=vggt_output / "point_conf.npy",
                output_path=root / "objects.json",
                debug_output_path=root / "debug.json",
                min_mask_area=1,
                min_point_conf=0.0,
            )

            by_track = {obj["track_id"]: obj for obj in payload["objects"]}
            self.assertEqual(by_track[1]["num_points_used"], 1)
            self.assertEqual(by_track[2]["num_points_used"], 6)
            self.assertEqual(by_track[3]["num_points_used"], 1)
            self.assertAlmostEqual(by_track[1]["confidence"], 1.0 / 6.0)
            self.assertEqual(by_track[2]["confidence"], 1.0)
            self.assertEqual(by_track[3]["confidence"], 1.0)
            self.assertLess(by_track[1]["confidence"], by_track[2]["confidence"])

    @unittest.skipIf(np is None or cv2 is None, "numpy and cv2 are required")
    def test_small_mask_is_skipped(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            tracks_json, point_map_path, point_conf_path = self._write_case(
                root=root,
                frame_indices=[0],
                point_values=[[[1.0, 1.0, 1.0]]],
            )

            payload = object_center.run_object_center(
                tracks_json_path=tracks_json,
                point_map_path=point_map_path,
                point_conf_path=point_conf_path,
                output_path=root / "objects.json",
                debug_output_path=root / "debug.json",
                min_mask_area=2,
                min_point_conf=0.0,
            )
            debug = json.loads((root / "debug.json").read_text())

            self.assertEqual(payload["objects"], [])
            self.assertEqual(
                debug["tracks"][0]["frames"][0]["skipped_reason"],
                "mask_area_below_min",
            )

    @unittest.skipIf(np is None or cv2 is None, "numpy and cv2 are required")
    def test_mask_resize_uses_nearest_neighbor(self) -> None:
        with TemporaryDirectory() as temp_dir:
            mask_path = Path(temp_dir) / "mask.png"
            small_mask = np.zeros((2, 2), dtype=np.uint8)
            small_mask[0, 0] = 255
            cv2.imwrite(str(mask_path), small_mask)

            resized = object_center._read_mask(
                mask_path=mask_path,
                expected_shape=(4, 4),
                cv2=cv2,
            )

            self.assertEqual(int(resized.sum()), 4)
            self.assertTrue(resized[0, 0])
            self.assertTrue(resized[1, 1])
            self.assertFalse(resized[2, 2])

    @unittest.skipIf(np is None, "numpy is required")
    def test_rejects_invalid_point_shapes(self) -> None:
        with self.assertRaises(ValueError):
            object_center._validate_point_shapes(
                point_map=np.zeros((2, 3, 3)),
                point_conf=np.zeros((2, 3, 3)),
            )

        with self.assertRaises(ValueError):
            object_center._validate_point_shapes(
                point_map=np.zeros((2, 3, 3, 3)),
                point_conf=np.zeros((2, 3, 3, 1)),
            )

    @unittest.skipIf(np is None, "numpy is required")
    def test_filters_nearly_overlapping_3d_boxes(self) -> None:
        def make_object(
            track_id: int,
            label: str,
            minimum: list[float],
            maximum: list[float],
            num_frames: int,
        ) -> dict[str, object]:
            return {
                "track_id": track_id,
                "label": label,
                "bbox_3d": {"aabb": {"min": minimum, "max": maximum}},
                "num_frames_used": num_frames,
                "num_points_used": num_frames * 100,
                "mean_score": 0.8,
            }

        objects = [
            make_object(1, "chair", [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], 10),
            make_object(2, "chair", [0.1, 0.0, 0.0], [1.1, 1.0, 1.0], 3),
            make_object(3, "office chair", [0.02, 0.0, 0.0], [1.02, 1.0, 1.0], 4),
            make_object(4, "chair", [0.5, 0.0, 0.0], [1.5, 1.0, 1.0], 5),
        ]

        kept, debug = object_center._filter_overlapping_objects(objects, np=np)

        self.assertEqual([obj["track_id"] for obj in kept], [1, 4])
        self.assertEqual(debug["input_object_count"], 4)
        self.assertEqual(debug["kept_object_count"], 2)
        self.assertEqual(debug["suppressed_object_count"], 2)
        self.assertEqual(
            {item["removed_track_id"] for item in debug["suppressions"]},
            {2, 3},
        )


    @unittest.skipIf(np is None or cv2 is None, "numpy and cv2 are required")
    def test_bbox_filter_suppresses_cross_label_tracks_with_repeated_mask_overlap(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            mask_dir = root / "masks"
            mask_dir.mkdir()
            tracks = {}
            for track_id in (1, 2):
                frames = []
                for frame_index in (0, 1):
                    mask = np.zeros((8, 8), dtype=np.uint8)
                    mask[1:7, 1:7] = 255
                    path = mask_dir / f"track_{track_id}_frame_{frame_index}.png"
                    cv2.imwrite(str(path), mask)
                    frames.append(
                        {
                            "frame_index": frame_index,
                            "mask_path": str(path.relative_to(root)),
                        }
                    )
                tracks[track_id] = {"track_id": track_id, "frames": frames}

            objects = [
                {
                    "track_id": 1,
                    "label": "specific label",
                    "bbox_3d": {"aabb": {"min": [0, 0, 0], "max": [1, 1, 1]}},
                    "num_frames_used": 2,
                    "num_points_used": 100,
                    "mean_score": 0.8,
                    "tagger_confidence": 0.9,
                },
                {
                    "track_id": 2,
                    "label": "broad label",
                    "bbox_3d": {"aabb": {"min": [0, 0, 0], "max": [2, 2, 1]}},
                    "num_frames_used": 10,
                    "num_points_used": 1000,
                    "mean_score": 0.9,
                    "tagger_confidence": 0.7,
                },
            ]

            kept, debug = object_center._filter_overlapping_objects(
                objects=objects,
                np=np,
                tracks_by_id=tracks,
                mask_base_dir=root,
                cv2=cv2,
            )

            self.assertEqual([obj["track_id"] for obj in kept], [1])
            suppression = debug["suppressions"][0]
            self.assertEqual(suppression["match_type"], "mask_duplicate_cross_label")
            self.assertEqual(suppression["mask_num_evaluated_frames"], 2)
            self.assertAlmostEqual(suppression["mask_iou_median"], 1.0)

    @unittest.skipIf(np is None or cv2 is None, "numpy and cv2 are required")
    def test_bbox_filter_keeps_nested_objects_with_disjoint_masks(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            mask_dir = root / "masks"
            mask_dir.mkdir()
            tracks = {}
            for track_id in (1, 2):
                frames = []
                for frame_index in (0, 1):
                    mask = np.zeros((8, 8), dtype=np.uint8)
                    if track_id == 1:
                        mask[1:4, 1:4] = 255
                    else:
                        mask[4:7, 4:7] = 255
                    path = mask_dir / f"track_{track_id}_frame_{frame_index}.png"
                    cv2.imwrite(str(path), mask)
                    frames.append(
                        {
                            "frame_index": frame_index,
                            "mask_path": str(path.relative_to(root)),
                        }
                    )
                tracks[track_id] = {"track_id": track_id, "frames": frames}

            objects = [
                {
                    "track_id": 1,
                    "label": "outer",
                    "bbox_3d": {"aabb": {"min": [0, 0, 0], "max": [1, 1, 1]}},
                    "num_frames_used": 2,
                    "num_points_used": 100,
                    "mean_score": 0.8,
                },
                {
                    "track_id": 2,
                    "label": "inner",
                    "bbox_3d": {"aabb": {"min": [0, 0, 0], "max": [2, 2, 1]}},
                    "num_frames_used": 2,
                    "num_points_used": 100,
                    "mean_score": 0.8,
                },
            ]

            kept, debug = object_center._filter_overlapping_objects(
                objects=objects,
                np=np,
                tracks_by_id=tracks,
                mask_base_dir=root,
                cv2=cv2,
            )

            self.assertEqual([obj["track_id"] for obj in kept], [1, 2])
            self.assertEqual(debug["suppressed_object_count"], 0)


    def test_bbox_filter_priority_uses_evidence_not_label_length(self) -> None:
        bounds = {"aabb": {"min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 1.0]}}
        objects = [
            {
                "track_id": 1,
                "label": "a very long label phrase",
                "bbox_3d": bounds,
                "num_frames_used": 5,
                "num_points_used": 100,
                "mean_score": 0.8,
            },
            {
                "track_id": 2,
                "label": "item",
                "bbox_3d": bounds,
                "num_frames_used": 5,
                "num_points_used": 200,
                "mean_score": 0.8,
            },
        ]

        kept, _ = object_center._filter_overlapping_objects(objects, np=np)

        self.assertEqual([obj["track_id"] for obj in kept], [2])


    def test_weak_track_filter_keeps_strong_transient_exception(self) -> None:
        objects = [
            {
                "track_id": 1,
                "label": "chair",
                "num_frames_used": 1,
                "num_points_used": 1500,
                "mean_score": 0.9,
            },
            {
                "track_id": 2,
                "label": "chair",
                "num_frames_used": 2,
                "num_points_used": 500,
                "mean_score": 0.7,
            },
            {
                "track_id": 3,
                "label": "chair",
                "num_frames_used": 5,
                "num_points_used": 100,
                "mean_score": None,
            },
        ]

        kept, debug = object_center._filter_weak_track_objects(
            objects=objects,
            min_track_frames=5,
            short_track_min_score=0.75,
            short_track_min_points=1000,
        )

        self.assertEqual([obj["track_id"] for obj in kept], [1, 3])
        self.assertEqual(debug["removed_object_count"], 1)
        self.assertEqual(debug["removals"][0]["track_id"], 2)

    def _write_case(
        self,
        root: Path,
        frame_indices: list[int],
        point_values: list[list[list[float]]],
    ) -> tuple[Path, Path, Path]:
        track_output = root / "grounded_sam2"
        mask_dir = track_output / "masks"
        vggt_output = root / "vggt"
        mask_dir.mkdir(parents=True)
        vggt_output.mkdir()

        height = 2
        width = 2
        point_map = np.zeros((len(frame_indices), height, width, 3), dtype=np.float32)
        point_conf = np.ones((len(frame_indices), height, width), dtype=np.float32)
        frames = []

        for array_index, frame_index in enumerate(frame_indices):
            mask = np.zeros((height, width), dtype=np.uint8)
            flat_mask = mask.reshape(-1)
            flat_points = point_map[array_index].reshape(-1, 3)
            for point_index, point in enumerate(point_values[array_index]):
                flat_mask[point_index] = 255
                flat_points[point_index] = point

            mask_name = f"frame_{frame_index:06d}_track_1.png"
            cv2.imwrite(str(mask_dir / mask_name), mask)
            frames.append(
                {
                    "frame_index": frame_index,
                    "mask_path": f"masks/{mask_name}",
                    "score": 0.5,
                }
            )

        tracks = {"tracks": [{"track_id": 1, "label": "box", "frames": frames}]}
        tracks_json = track_output / "tracks.json"
        tracks_json.write_text(json.dumps(tracks), encoding="utf-8")

        point_map_path = vggt_output / "point_map.npy"
        point_conf_path = vggt_output / "point_conf.npy"
        np.save(point_map_path, point_map)
        np.save(point_conf_path, point_conf)
        return tracks_json, point_map_path, point_conf_path


if __name__ == "__main__":
    unittest.main()
