from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

import pytest
from PIL import Image

from egolayout.benchmark.manifest import build_manifest
from egolayout.benchmark.queries import (
    _label_sampling_weight,
    _sample_evaluation_targets,
    _visible_ego4d_bbox_zbuffer,
    _visible_scannet,
    _visible_scannet_bbox_zbuffer,
    compile_scene_ground_truth,
)
from egolayout.evaluation.metrics import score_scene
from egolayout.evaluation.openai_client import run_inference
from egolayout.evaluation.progress import SceneProgress
from egolayout.evaluation.schema import parse_and_validate, parse_and_validate_with_metadata


def _write_scene(root: Path, name: str, x: float = 0.0) -> Path:
    scene = root / name
    images = scene / "multiview_images"
    images.mkdir(parents=True)
    selection = []
    for index in range(2):
        filename = f"view_{index}.jpg"
        Image.new("RGB", (100, 80), (20 + index, 30, 40)).save(images / filename)
        selection.append(
            {
                "order": index,
                "output_file": filename,
                "camera_center": [0.2 * index, 0.0, 0.0],
                "camera_forward": [0.0, 0.0, 1.0],
            }
        )
    (images / "selection.json").write_text(json.dumps(selection), encoding="utf-8")
    payload = {
        "objects": [
            {
                "track_id": 7,
                "label": "office chair",
                "center_3d": [x, 0.0, 2.0],
                "bbox_3d": {"aabb": {"min": [x - 0.3, -0.5, 1.7], "max": [x + 0.3, 0.5, 2.3]}},
                "orientation_3d": {
                    "available": True,
                    "confidence": 0.9,
                    "forward": [1.0, 0.0, 0.0],
                },
            }
        ]
    }
    (scene / "objects_oriented.json").write_text(json.dumps(payload), encoding="utf-8")
    return scene


def test_manifest_sampling_is_frozen_and_deterministic(tmp_path: Path) -> None:
    scannet = tmp_path / "scannet"
    ego = tmp_path / "ego"
    scan = _write_scene(scannet, "scan_a")
    selection_path = scan / "multiview_images" / "selection.json"
    selected_images = json.loads(selection_path.read_text(encoding="utf-8"))
    selected_images[0]["frame_index"] = 0
    selected_images[1]["frame_index"] = 8
    selection_path.write_text(
        json.dumps(
            {
                "source": "ScanNet++ iPhone RGB",
                "camera_convention": "opencv_c2w_x_right_y_down_z_forward",
                "coordinate_anchor": {"frame_index": 0},
                "selected_images": selected_images,
            }
        ),
        encoding="utf-8",
    )
    legacy_scan = _write_scene(scannet, "scan_legacy")
    legacy_selection = legacy_scan / "multiview_images" / "selection.json"
    legacy_selection.write_text(
        json.dumps(
            {
                "source": "ScanNet++ DSLR 2MP",
                "selected_images": json.loads(legacy_selection.read_text(encoding="utf-8")),
            }
        ),
        encoding="utf-8",
    )
    for index in range(5):
        _write_scene(ego, f"ego_{index}")

    first = build_manifest(tmp_path / "first.json", scannet, ego, ego4d_count=3, seed=17)
    second = build_manifest(tmp_path / "second.json", scannet, ego, ego4d_count=3, seed=17)
    first_ids = [scene["scene_id"] for scene in first["scenes"]]
    second_ids = [scene["scene_id"] for scene in second["scenes"]]
    assert first_ids == second_ids
    assert first["counts"]["scannetpp"] == 1
    assert first["counts"]["ego4d_selected"] == 3


def test_manifest_can_limit_scannet_or_select_all(tmp_path: Path) -> None:
    scannet = tmp_path / "scannet"
    ego = tmp_path / "ego"
    ego.mkdir()
    for index in range(5):
        scene = _write_scene(scannet, f"scan_{index}")
        selection_path = scene / "multiview_images" / "selection.json"
        selected_images = json.loads(selection_path.read_text(encoding="utf-8"))
        for frame_index, item in enumerate(selected_images):
            item["frame_index"] = frame_index * 8
        selection_path.write_text(
            json.dumps(
                {
                    "source": "ScanNet++ iPhone RGB",
                    "camera_convention": "opencv_c2w_x_right_y_down_z_forward",
                    "coordinate_anchor": {"frame_index": 0},
                    "selected_images": selected_images,
                }
            ),
            encoding="utf-8",
        )

    first = build_manifest(
        tmp_path / "limited_first.json",
        scannet,
        ego,
        ego4d_count=0,
        seed=31,
        scannet_count=2,
    )
    second = build_manifest(
        tmp_path / "limited_second.json",
        scannet,
        ego,
        ego4d_count=0,
        seed=31,
        scannet_count=2,
    )
    all_scenes = build_manifest(
        tmp_path / "all.json",
        scannet,
        ego,
        ego4d_count=0,
        scannet_count=0,
    )

    assert [item["scene_id"] for item in first["scenes"]] == [
        item["scene_id"] for item in second["scenes"]
    ]
    assert first["counts"]["scannetpp_eligible"] == 5
    assert first["counts"]["scannetpp_selected"] == 2
    assert all_scenes["counts"]["scannetpp_selected"] == 5


def test_scene_progress_reports_processed_and_remaining(capsys) -> None:
    progress = SceneProgress("test", 3)
    progress.update(scene_id="scene_a", status="complete", details={"complete": 1})
    progress.update(scene_id="scene_b", status="failed", details={"complete": 1, "failed": 1})
    progress.log("[task_eva:test:error] scene=scene_b status_code=503 error=unavailable")
    progress.finish(details={"complete": 1, "failed": 1})

    output = capsys.readouterr().err
    assert "2/3" in output
    assert "remaining=1" in output
    assert "scene=scene_b" in output
    assert "status_code=503 error=unavailable" in output


def test_ego_ground_truth_and_exact_score(tmp_path: Path) -> None:
    scene_dir = _write_scene(tmp_path, "ego_scene")
    scene = {
        "scene_id": scene_dir.name,
        "source": "ego4d",
        "scene_dir": str(scene_dir),
        "selection_path": str(scene_dir / "multiview_images" / "selection.json"),
        "ground_truth_source_path": str(scene_dir / "objects_oriented.json"),
        "images": [
            {"path": str(scene_dir / "multiview_images" / f"view_{index}.jpg"), "name": f"view_{index}.jpg"}
            for index in range(2)
        ],
    }
    gt = compile_scene_ground_truth(scene)
    assert gt["target"]["objects"][0]["label"] == "office_chair"
    assert gt["target"]["objects"][0]["observed_in"] == [1, 2]
    response = {
        "request_status": "complete",
        "parsed_output": gt["target"],
        "validation_errors": [],
    }
    report = score_scene(gt, response)
    metrics = report["metrics"]
    assert metrics["object_visibility"]["mean_view_iou"] == 1.0
    assert metrics["cross_view_identity"]["exact_accuracy"] == 1.0
    assert metrics["position"]["axis_accuracy"] == 1.0
    assert metrics["size"]["axis_accuracy"] == 1.0


def test_scannet_legacy_dslr_selection_is_not_forced_into_anchor_frame(tmp_path: Path) -> None:
    scene_dir = _write_scene(tmp_path, "scan_scene")
    selection_path = scene_dir / "multiview_images" / "selection.json"
    legacy_images = json.loads(selection_path.read_text(encoding="utf-8"))
    selection_path.write_text(
        json.dumps({"source": "ScanNet++ DSLR 2MP", "selected_images": legacy_images}),
        encoding="utf-8",
    )
    scene = {
        "scene_id": scene_dir.name,
        "source": "scannetpp",
        "scene_dir": str(scene_dir),
        "selection_path": str(selection_path),
        "ground_truth_source_path": str(scene_dir / "objects_oriented.json"),
        "images": [
            {"path": str(scene_dir / "multiview_images" / f"view_{index}.jpg"), "name": f"view_{index}.jpg"}
            for index in range(2)
        ],
    }
    gt = compile_scene_ground_truth(scene)
    assert gt["evaluation_status"] == "gt_unavailable"
    assert "DSLR" in gt["evaluation_status_reason"]


def test_schema_normalizes_equivalent_formats_and_clamps_codes() -> None:
    payload = {
        "objects": [
            {
                "id": "o2",
                "label": "Office Chair",
                "observed_in": [3, 1, 1],
                "position_code": {"x": -4, "y": 0.2, "z": 3},
                "size_code": {"w": 1, "h": 2, "d": 1},
                "heading_code": [0, 0, 1],
            }
        ]
    }
    parsed, errors, metadata = parse_and_validate_with_metadata(
        f"```json\n{json.dumps(payload)}\n```", 3
    )
    assert errors == []
    assert metadata["raw_json_valid"] is False
    assert metadata["extraction"] == "markdown_fence"
    assert metadata["normalization_actions"]
    obj = parsed["objects"][0]
    assert obj["id"] == "o1"
    assert obj["label"] == "office_chair"
    assert obj["observed_in"] == [1, 3]
    assert obj["position_code"] == {"x": -2, "y": 0, "z": 2}
    assert obj["heading_code"] == {"x": 0, "y": 0, "z": 1}


def test_schema_still_rejects_unrecoverable_payload() -> None:
    parsed, errors = parse_and_validate("not JSON and no object", 3)
    assert parsed is None
    assert errors[0].startswith("invalid_json")


def test_schema_repairs_missing_quotes_only_for_id_and_label() -> None:
    raw = '''```{
      "objects": [
        {
          "id": "o1,
          "label": "window,
          "observed_in": [1, 2],
          "position_code": {"x": 0, "y": 0, "z": 1},
          "size_code": {"w": 2, "h": 2, "d": 1},
          "heading_code": null
        },
        {
          "id": o2,
          "label": shelf,
          "observed_in": [2, 3],
          "position_code": {"x": 1, "y": 0, "z": 2},
          "size_code": {"w": 3, "h": 2, "d": 1},
          "heading_code": null
        }
      ]
    }`'''
    parsed, errors, metadata = parse_and_validate_with_metadata(raw, 3)
    assert errors == []
    assert metadata["extraction"] == "repaired_json"
    assert [(item["id"], item["label"]) for item in parsed["objects"]] == [
        ("o1", "window"),
        ("o2", "shelf"),
    ]



def test_schema_repairs_python_literal_aliases_and_string_vectors() -> None:
    raw = """{'objects': [{
      'id': 'wrong', 'name': 'Office Chair', 'views': '1, 3',
      'position': '[3, 0, -3]', 'size': (1, 2, 3),
      'orientation': None,
    }]}"""
    parsed, errors, metadata = parse_and_validate_with_metadata(raw, 3)
    assert errors == []
    assert metadata["extraction"] == "python_literal"
    obj = parsed["objects"][0]
    assert obj["id"] == "o1"
    assert obj["label"] == "office_chair"
    assert obj["observed_in"] == [1, 3]
    assert obj["position_code"] == {"x": 2, "y": 0, "z": -2}
    assert obj["size_code"] == {"w": 1, "h": 2, "d": 3}
    assert any("renamed_to" in action for action in metadata["normalization_actions"])


def test_schema_repairs_unquoted_known_keys_values_and_trailing_commas() -> None:
    raw = """{objects: [{
      id: o1, label: desk, observed_in: [1, 2],
      position_code: {x: 0, y: 1, z: 2},
      size_code: {w: 1, h: 2, d: 3}, heading_code: null,
    },],}"""
    parsed, errors, metadata = parse_and_validate_with_metadata(raw, 3)
    assert errors == []
    assert metadata["extraction"] == "repaired_json"
    assert parsed["objects"][0]["label"] == "desk"


def test_schema_recovers_only_complete_objects_from_truncated_output() -> None:
    raw = """{
      \"objects\": [
        {
          \"id\": \"o1\", \"label\": \"desk\", \"observed_in\": [1, 2],
          \"position_code\": {\"x\": 0, \"y\": 1, \"z\": 2},
          \"size_code\": {\"w\": 1, \"h\": 2, \"d\": 3},
          \"heading_code\": null
        },
        {\"id\": \"o2\", \"label\": \"chair\", \"observed_in\": [1]
    """
    parsed, errors, metadata = parse_and_validate_with_metadata(raw, 3)
    assert errors == []
    assert metadata["extraction"] == "partial_objects"
    assert [item["label"] for item in parsed["objects"]] == ["desk"]

def test_fixed_target_metrics_use_exact_supplied_labels() -> None:
    gt = {
        "scene_id": "scene",
        "source": "scannetpp",
        "num_views": 3,
        "evaluation_status": "evaluable",
        "evaluation_query": {
            "objects": [
                {"id": "o1", "label": "mirror_frame"},
                {"id": "o2", "label": "nightstand"},
            ]
        },
        "target": {
            "objects": [
                {
                    "id": "o1", "label": "mirror_frame", "observed_in": [1, 2],
                    "position_code": {"x": -1, "y": 1, "z": 0},
                    "size_code": {"w": 2, "h": 2, "d": 1}, "heading_code": None,
                },
                {
                    "id": "o2", "label": "nightstand", "observed_in": [1],
                    "position_code": {"x": 1, "y": -1, "z": 0},
                    "size_code": {"w": 1, "h": 1, "d": 1}, "heading_code": None,
                },
            ]
        },
    }
    prediction = {
        "objects": [
            {
                "id": "o1", "label": "mirror_frame", "observed_in": [1, 2],
                "position_code": {"x": -2, "y": 1, "z": 1},
                "size_code": {"w": 2, "h": 2, "d": 1}, "heading_code": None,
            },
            {
                "id": "o2", "label": "nightstand", "observed_in": [1],
                "position_code": {"x": 0, "y": -1, "z": 1},
                "size_code": {"w": 1, "h": 1, "d": 1}, "heading_code": None,
            },
        ]
    }
    response = {
        "request_status": "complete",
        "raw_content": f"```json\n{json.dumps(prediction)}\n```",
    }
    metrics = score_scene(gt, response)["metrics"]
    assert metrics["evaluation"]["queried_object_count"] == 2
    assert metrics["evaluation"]["matched_output_count"] == 2
    assert metrics["object_visibility"]["mean_view_iou"] == 1.0
    assert metrics["cross_view_identity"]["exact_accuracy"] == 1.0
    assert metrics["position"]["axis_accuracy"] == pytest.approx(1.0 / 3.0)
    assert metrics["size"]["axis_accuracy"] == 1.0


def test_fixed_target_metrics_handle_missing_outputs() -> None:
    gt = {
        "scene_id": "scene",
        "source": "scannetpp",
        "num_views": 3,
        "evaluation_status": "evaluable",
        "evaluation_query": {
            "objects": [
                {"id": "o1", "label": "chair"},
                {"id": "o2", "label": "table"},
            ]
        },
        "target": {
            "objects": [
                {
                    "id": "o1",
                    "label": "chair",
                    "observed_in": [1, 2],
                    "position_code": {"x": 0, "y": 0, "z": 1},
                    "size_code": {"w": 1, "h": 2, "d": 1},
                    "heading_code": {"x": 0, "y": 0, "z": 1},
                },
                {
                    "id": "o2",
                    "label": "table",
                    "observed_in": [1, 3],
                    "position_code": {"x": 1, "y": 0, "z": 1},
                    "size_code": {"w": 2, "h": 2, "d": 2},
                    "heading_code": {"x": 1, "y": 0, "z": 0},
                },
            ]
        },
    }
    prediction = {"objects": [dict(gt["target"]["objects"][0])]}
    response = {
        "request_status": "complete",
        "parsed_output": prediction,
        "validation_errors": [],
    }

    metrics = score_scene(gt, response)["metrics"]

    assert metrics["evaluation"]["queried_object_count"] == 2
    assert metrics["evaluation"]["matched_output_count"] == 1
    assert metrics["object_visibility"]["mean_view_iou"] == 0.5
    assert metrics["cross_view_identity"] == {"exact_accuracy": 1.0, "support": 1}
    assert metrics["position"]["axis_accuracy"] == 0.5
    assert metrics["size"]["axis_accuracy"] == 0.5
    assert metrics["heading"]["within_45_degrees"] == 1.0
    assert metrics["heading"]["support"] == 1
    assert metrics["heading"]["eligible_gt_support"] == 2

    assert metrics["heading"]["mean_angular_deviation_degrees"] == 90.0
    assert metrics["heading"]["normalized_angular_deviation"] == 0.5

    prediction["objects"][0]["observed_in"] = [1]
    assert score_scene(gt, response)["metrics"]["cross_view_identity"] == {
        "exact_accuracy": 0.0, "support": 1
    }
    missing = score_scene(gt, None)["metrics"]
    assert missing["cross_view_identity"] == {
        "exact_accuracy": None, "support": 0
    }
    assert missing["heading"]["within_45_degrees"] is None
    assert missing["heading"]["support"] == 0

    # The chair's GT heading is +Z. A 45-degree error counts, and a 90-degree error is a miss.
    for direction, expected in (({"x": 1, "y": 0, "z": 1}, 1.0), ({"x": 1, "y": 0, "z": 0}, 0.0)):
        prediction["objects"][0]["heading_code"] = direction
        heading = score_scene(gt, response)["metrics"]["heading"]
        assert heading["within_45_degrees"] == expected
        assert heading["support"] == 1

    for invalid in (None, {"x": 0, "y": 1, "z": 0}, {"x": "NaN", "y": 0, "z": 1}):
        prediction["objects"][0]["heading_code"] = invalid
        metrics = score_scene(gt, response)["metrics"]
        assert metrics["evaluation"]["matched_output_count"] == 1
        assert metrics["heading"]["within_45_degrees"] is None
        assert metrics["heading"]["support"] == 0
        assert metrics["heading"]["eligible_gt_support"] == 2


def test_repeated_label_query_approximately_matches_a_fixed_candidate_set() -> None:
    first = {
        "id": "a1", "label": "chair", "observed_in": [1, 2],
        "position_code": {"x": -2, "y": 0, "z": 1},
        "size_code": {"w": 1, "h": 2, "d": 1}, "heading_code": None,
    }
    second = {
        "id": "a2", "label": "chair", "observed_in": [1, 3],
        "position_code": {"x": 2, "y": 0, "z": 1},
        "size_code": {"w": 2, "h": 2, "d": 2}, "heading_code": None,
    }
    reference = dict(first)
    reference["id"] = "o1"
    gt = {
        "scene_id": "repeated",
        "source": "scannetpp",
        "num_views": 3,
        "evaluation_status": "evaluable",
        "evaluation_query": {
            "objects": [
                {
                    "id": "o1",
                    "label": "chair",
                    "candidate_all_target_ids": ["a1", "a2"],
                }
            ]
        },
        "target": {"objects": [reference]},
        "all_target": {"objects": [first, second]},
    }
    prediction = dict(second)
    prediction["id"] = "o1"

    metrics = score_scene(
        gt,
        {"request_status": "complete", "parsed_output": {"objects": [prediction]}},
    )["metrics"]

    assert metrics["object_visibility"]["mean_view_iou"] == 1.0
    assert metrics["cross_view_identity"]["exact_accuracy"] == 1.0
    assert metrics["position"]["axis_accuracy"] == 1.0
    assert metrics["size"]["axis_accuracy"] == 1.0


def test_target_sampling_is_deterministic_adaptive_and_scene_unique() -> None:
    objects = []
    instances = []
    for index in range(16):
        label = f"label_{index}" if index < 14 else "duplicate"
        objects.append(
            {
                "id": f"o{index + 1}",
                "label": label,
                "observed_in": [1, 2] if index % 2 == 0 else [1],
                "position_code": {"x": 0, "y": 0, "z": 0},
                "size_code": {"w": 1, "h": 1, "d": 1},
                "heading_code": {"x": 1, "y": 0, "z": 0} if index == 0 else None,
            }
        )
        instances.append({"id": f"o{index + 1}", "source_object_id": index})

    first, _, metadata = _sample_evaluation_targets("scene-a", objects, instances)
    second, _, _ = _sample_evaluation_targets("scene-a", objects, instances)

    assert first == second
    assert metadata["desired_count"] == 4
    assert metadata["selected_count"] == 4
    assert len({item["label"] for item in first}) == 4
    assert metadata["distinct_label_count"] == 15
    assert _label_sampling_weight(1) > _label_sampling_weight(2)
    assert _label_sampling_weight(2) > _label_sampling_weight(10)
    assert any(isinstance(item["heading_code"], dict) for item in first)
    assert any(len(item["observed_in"]) > 1 for item in first)
    assert any(len(item["observed_in"]) == 1 for item in first)


def test_scannet_visibility_accepts_a_recognizable_partial_bbox() -> None:
    import numpy as np

    center = np.asarray([0.0, 1.10, 1.0])  # Center projects below a 100px image.
    corners = np.asarray(
        [[x, y, z] for x in (-0.30, 0.30) for y in (0.80, 1.20) for z in (1.0, 1.0)]
    )
    view = {
        "transform_matrix": np.eye(4).tolist(),
        "intrinsic": [[50.0, 0.0, 50.0], [0.0, 50.0, 50.0], [0.0, 0.0, 1.0]],
    }
    assert _visible_scannet(center, corners, view, {}, (100, 100))


def test_scannet_bbox_zbuffer_estimates_object_occlusion() -> None:
    import numpy as np

    def box(x_min: float, x_max: float, z_min: float, z_max: float) -> np.ndarray:
        return np.asarray(
            [
                [x, y, z]
                for x in (x_min, x_max)
                for y in (-0.5, 0.5)
                for z in (z_min, z_max)
            ],
            dtype=np.float64,
        )

    corners = [
        box(-0.5, 0.5, 2.0, 3.0),
        box(-0.5, 0.5, 4.0, 5.0),
        box(2.0, 3.0, 4.0, 5.0),
        box(-0.3, 0.3, 2.8, 3.2),
    ]
    centers = [np.mean(item, axis=0) for item in corners]
    view = {
        "transform_matrix": np.eye(4).tolist(),
        "intrinsic": [[100.0, 0.0, 100.0], [0.0, 100.0, 100.0], [0.0, 0.0, 1.0]],
    }

    observed = _visible_scannet_bbox_zbuffer(
        centers,
        corners,
        [view],
        [(200, 200)],
    )

    assert observed == [[1], [], [1], [1]]


def test_ego4d_bbox_zbuffer_estimates_object_occlusion() -> None:
    import numpy as np

    def box(x_min: float, x_max: float, z_min: float, z_max: float) -> np.ndarray:
        return np.asarray(
            [
                [x, y, z]
                for x in (x_min, x_max)
                for y in (-0.5, 0.5)
                for z in (z_min, z_max)
            ],
            dtype=np.float64,
        )

    corners = [
        box(-0.5, 0.5, 2.0, 3.0),
        box(-0.5, 0.5, 4.0, 5.0),
        box(2.0, 3.0, 4.0, 5.0),
    ]
    observed = _visible_ego4d_bbox_zbuffer(
        [np.mean(item, axis=0) for item in corners],
        corners,
        [{"camera_center": [0.0, 0.0, 0.0], "camera_forward": [0.0, 0.0, 1.0]}],
        [(200, 200)],
        depth_tolerance=0.1,
        attached_box_gap=0.05,
    )

    assert observed == [[1], [], [1]]


@pytest.mark.parametrize("api_format", ["openai", "anthropic"])
def test_api_runner_saves_raw_response_and_resumes(
    tmp_path: Path, monkeypatch, api_format: str
) -> None:
    scene_dir = _write_scene(tmp_path, "ego_scene")
    manifest = {
        "version": 1,
        "scenes": [
            {
                "scene_id": "ego_scene",
                "source": "ego4d",
                "scene_dir": str(scene_dir),
                "selection_path": str(scene_dir / "multiview_images" / "selection.json"),
                "ground_truth_source_path": str(scene_dir / "objects_oriented.json"),
                "images": [
                    {"path": str(scene_dir / "multiview_images" / f"view_{index}.jpg"), "name": f"view_{index}.jpg"}
                    for index in range(2)
                ],
            }
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    ground_truth_dir = tmp_path / "ground_truth"
    ground_truth_path = ground_truth_dir / "ego4d" / "ego_scene.json"
    ground_truth_path.parent.mkdir(parents=True)
    ground_truth_path.write_text(
        json.dumps(compile_scene_ground_truth(manifest["scenes"][0])), encoding="utf-8"
    )
    content = json.dumps(
        {
            "objects": [
                {
                    "id": "o1",
                    "label": "office_chair",
                    "observed_in": [1, 2],
                    "position_code": {"x": 0, "y": 0, "z": 0},
                    "size_code": {"w": 2, "h": 2, "d": 2},
                    "heading_code": None,
                }
            ]
        }
    )
    calls = []
    caller_thread = threading.get_ident()

    class Response:
        status = 200
        headers = {"x-request-id": "request-1"}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            if api_format == "anthropic":
                payload = {
                    "type": "message",
                    "content": [{"type": "text", "text": content}],
                    "usage": {"input_tokens": 30, "output_tokens": 12},
                }
            else:
                payload = {
                    "choices": [{"message": {"content": content}}],
                    "usage": {"input_tokens": 30, "output_tokens": 12},
                }
            return json.dumps(payload).encode()

    def fake_urlopen(request, timeout):
        assert threading.get_ident() == caller_thread
        request_payload = json.loads(request.data)
        assert request.get_header("Authorization").startswith("Bearer ")
        assert request.get_header("User-agent").startswith("Mozilla/5.0")
        if api_format == "anthropic":
            assert request.full_url == "http://localhost:8000/v1/messages"
            assert request_payload["system"]
            assert request_payload["thinking"] == {"type": "disabled"}
            content_parts = request_payload["messages"][0]["content"]
            assert [part["type"] for part in content_parts[1:]] == ["image", "image"]
            assert all(part["source"]["type"] == "base64" for part in content_parts[1:])
            assert request.get_header("X-api-key")
            assert request.get_header("Anthropic-version") == "2023-06-01"
        else:
            assert request.full_url == "http://localhost:8000/v1/chat/completions"
            assert request_payload["messages"][0]["role"] == "system"
            content_parts = request_payload["messages"][1]["content"]
            assert [part["type"] for part in content_parts[1:]] == ["image_url", "image_url"]
            assert all(
                part["image_url"]["url"].startswith("data:image/jpeg;base64,")
                for part in content_parts[1:]
            )
            assert request.get_header("Anthropic-version") is None
        assert "- o1: office_chair" in content_parts[0]["text"]
        calls.append((request, timeout))
        return Response()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    run_dir = tmp_path / "run"
    summary = run_inference(
        manifest_path,
        run_dir,
        ground_truth_dir,
        model="test-model",
        base_url="http://localhost:8000/v1",
        api_format=api_format,
        prompt_path=Path(__file__).parents[1] / "egolayout" / "evaluation" / "prompt.md",
        workers=1,
    )
    assert summary["counts"]["complete"] == 1
    response_path = run_dir / "responses" / "ego4d" / "ego_scene.json"
    saved = json.loads(response_path.read_text(encoding="utf-8"))
    assert saved["raw_content"] == content
    assert saved["usage"]["output_tokens"] == 12
    assert saved["validation_errors"] == []

    summary = run_inference(
        manifest_path,
        run_dir,
        ground_truth_dir,
        model="test-model",
        base_url="http://localhost:8000/v1",
        api_format=api_format,
        prompt_path=Path(__file__).parents[1] / "egolayout" / "evaluation" / "prompt.md",
        workers=1,
    )
    assert summary["counts"]["reused"] == 1
    assert len(calls) == 1

    summary = run_inference(
        manifest_path,
        run_dir,
        ground_truth_dir,
        model="test-model",
        base_url="http://localhost:8000/v1",
        api_format=api_format,
        prompt_path=Path(__file__).parents[1] / "egolayout" / "evaluation" / "prompt.md",
        workers=1,
        reuse_completed=False,
    )
    assert summary["counts"]["complete"] == 1
    assert len(calls) == 2

    with pytest.raises(ValueError, match="different evaluation"):
        run_inference(
            manifest_path,
            run_dir,
            ground_truth_dir,
            model="different-model",
            base_url="http://localhost:8000/v1",
            api_format=api_format,
            prompt_path=Path(__file__).parents[1] / "egolayout" / "evaluation" / "prompt.md",
            workers=1,
        )
