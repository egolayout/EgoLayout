from collections import Counter
import json
from types import SimpleNamespace

from PIL import Image
import pytest

from egolayout.study.prepare import prepare
from egolayout.study.server import Store
from egolayout.study.study import validate_materials
from egolayout.study.task_protocol import TASK_PROTOCOL


def test_prepared_study_has_balanced_slots_and_one_fixed_reference(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    gt_dir, descriptions = tmp_path / "queries", tmp_path / "descriptions"
    (gt_dir / "scannetpp").mkdir(parents=True)
    images = []
    for view in range(3):
        image = tmp_path / f"view-{view}.png"
        Image.new("RGB", (32, 24), color=(view * 32, 100, 160)).save(image)
        images.append({"name": image.name, "path": str(image)})
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"selected_images": []}))
    names = ["chair", "table", "sofa", "desk"]
    targets = [{
        "id": f"o{i + 1}", "label": label, "observed_in": [1, 2, 3],
        "position_code": {"x": i-1, "y": 0, "z": 0},
        "size_code": {"w": 1, "h": 2, "d": 1}, "heading_code": {"x": 0, "y": 0, "z": 1},
    } for i, label in enumerate(names)]
    rows, entries = [], []
    for i in range(20):
        scene_id = f"scene-{i:02d}"
        row = {"scene_id": scene_id, "source": "scannetpp", "images": images, "selection_path": str(selection)}
        rows.append(row)
        gt = {
            "scene_id": scene_id, "evaluation_status": "evaluable", "images": [item["name"] for item in images],
            "all_target": {"objects": targets}, "all_instances": [{"id": obj["id"]} for obj in targets],
            "coordinate_frame": {}, "coding_policy": {},
        }
        (gt_dir / "scannetpp" / f"{scene_id}.json").write_text(json.dumps(gt))
        description_dir = descriptions / "scannetpp" / scene_id
        description_dir.mkdir(parents=True)
        (description_dir / "scene_description.md").write_text("Objects occupy different horizontal positions.")
        entries.append({"scene_id": scene_id, "target_ids": [obj["id"] for obj in targets]})
    manifest_path.write_text(json.dumps({"version": 1, "scenes": rows}))
    spec = tmp_path / "study.json"
    spec.write_text(json.dumps({"practice": entries[:4], "formal": [entries[i:i+4] for i in range(4, 20, 4)]}))
    runtime, materials = tmp_path / "runtime", tmp_path / "materials"
    prepare(SimpleNamespace(spec=spec, manifest=manifest_path, ground_truth=gt_dir,
                            descriptions=descriptions, data_dir=runtime, materials_root=materials))
    store = Store(runtime, materials_root=materials)
    validate_materials(store)
    schedule = store.study_plan["slots"]
    assert len(schedule) == 16
    assert all(len(slot["schedule"]) == 20 for slot in schedule)
    counts = Counter(
        (trial["scene_code"], trial["condition"], trial["within_block"])
        for slot in schedule for trial in slot["schedule"] if trial["stage"] == "formal"
    )
    assert len(counts) == 256 and set(counts.values()) == {1}
    first = schedule[0]["schedule"][0]
    preview = store.create({"mode": "preview", "schedule": [first]})
    assert preview["task_protocol"] == TASK_PROTOCOL
    assert preview["current"]["reference_object_id"] == "o2"
    assert preview["current"]["task_target_ids"] == ["o1", "o3", "o4"]
    assert store.materials(preview)["images"]


def test_formal_sessions_require_a_prepared_plan(tmp_path):
    store = Store(tmp_path)
    with pytest.raises(ValueError, match="Prepare the study plan"):
        store.create({"mode": "formal", "study_slot": "P01"})
