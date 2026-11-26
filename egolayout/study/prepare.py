"""Prepare a 16-participant, four-condition study from reviewed benchmark inputs."""

import argparse
import base64
import copy
import json
from pathlib import Path

from egolayout.benchmark.manifest import load_manifest

from .reviewed_materials import relations
from .server import Store, atomic_json
from .study import validate_materials

CONDITIONS = "ABCD"
ORDERS = ("ABDC", "BCAD", "CDBA", "DACB")
SETS = ("S1", "S2", "S3", "S4")


def build_plan(practice, formal):
    if len(practice) != 4 or len(formal) != 4 or any(len(group) != 4 for group in formal):
        raise ValueError("Choose four practice scenes and four sets of four formal scenes.")
    ordered = practice + [row for group in formal for row in group]
    if len({row["scene_id"] for row in ordered}) != 20:
        raise ValueError("Each practice and formal scene must be distinct.")
    slots = []
    for group_index, order in enumerate(ORDERS):
        for shift in range(4):
            assignment = {condition: SETS[(i + shift) % 4] for i, condition in enumerate(CONDITIONS)}
            schedule = [{
                "scene_key": practice[CONDITIONS.index(condition)]["scene_key"],
                "scene_code": practice[CONDITIONS.index(condition)]["code"],
                "condition": condition, "stage": "practice", "time_limit_seconds": None,
            } for condition in order]
            for block, condition in enumerate(order, 1):
                scene_set = assignment[condition]
                candidates = formal[SETS.index(scene_set)]
                rotation = group_index
                block_scenes = candidates[rotation:] + candidates[:rotation]
                schedule.extend({
                    "scene_key": row["scene_key"], "scene_code": row["code"],
                    "condition": condition, "stage": "formal", "block": block,
                    "scene_set": scene_set, "within_block": within, "time_limit_seconds": 300,
                } for within, row in enumerate(block_scenes, 1))
            slots.append({
                "participant": f"P{len(slots) + 1:02d}", "order": order,
                "condition_sets": assignment, "schedule": schedule,
            })
    return {"version": "egolayout-anchored-study", "scenes": ordered, "slots": slots,
            "ready_for_formal_collection": False}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def import_study_scene(store, entry, benchmark_scene, ground_truth, descriptions, code, scene_set):
    scene_id = entry["scene_id"]
    source = benchmark_scene["source"]
    gt = read_json(ground_truth / source / f"{scene_id}.json")
    if gt["scene_id"] != scene_id or gt.get("evaluation_status") != "evaluable":
        raise ValueError(f"Scene is unavailable for study preparation: {scene_id}")
    photos = benchmark_scene["images"]
    if len(photos) != 3:
        raise ValueError(f"Study scene requires three views: {scene_id}")
    selected = entry["target_ids"]
    if len(selected) != 4 or len(set(selected)) != 4:
        raise ValueError(f"Select four distinct study targets for {scene_id}.")
    objects = {obj["id"]: obj for obj in gt["all_target"]["objects"]}
    instances = {obj["id"]: obj for obj in gt["all_instances"]}
    targets = [copy.deepcopy(objects[identifier]) for identifier in selected]
    anchor = min(targets, key=lambda item: sum(value ** 2 for value in item["position_code"].values()))
    if not any(obj["heading_code"] is not None for obj in targets if obj is not anchor):
        raise ValueError(f"Choose at least one heading-eligible movable target for {scene_id}.")
    structured = {
        "scene_id": scene_id,
        "target": {"objects": targets},
        "instances": [instances[identifier] for identifier in selected],
        "images": gt["images"],
        "coordinate_frame": gt["coordinate_frame"],
        "coding_policy": gt["coding_policy"],
    }
    description_path = descriptions / source / scene_id / "scene_description.md"
    photo_payload = [{"name": item["name"], "data": base64.b64encode(Path(item["path"]).read_bytes()).decode()}
                     for item in photos]
    imported = store.import_scene({
        "scene_id": scene_id, "title": entry.get("title", scene_id), "structured": structured,
        "description": description_path.read_text(encoding="utf-8"), "images": photo_payload,
    }, source_files={"source_selection.json": Path(benchmark_scene["selection_path"]).read_bytes()})
    return {
        "code": code, "role": "practice" if scene_set == "practice" else "formal",
        "scene_set": scene_set, "scene_id": scene_id, "scene_key": imported["key"],
        "title": imported["title"], "targets": selected,
        "labels": [obj["label"] for obj in targets], "relations": relations(targets),
        "target_aliases": entry.get("target_aliases", {}),
        "eligible_headings": sum(obj["heading_code"] is not None for obj in targets),
    }


def prepare(args):
    spec = read_json(args.spec)
    groups = spec["formal"]
    if len(spec["practice"]) != 4 or len(groups) != 4 or any(len(group) != 4 for group in groups):
        raise ValueError("Choose four practice scenes and four sets of four formal scenes.")
    entries = spec["practice"] + [entry for group in groups for entry in group]
    scene_ids = [entry["scene_id"] for entry in entries]
    if len(set(scene_ids)) != 20:
        raise ValueError("Use 20 distinct scene IDs.")
    scans = {row["scene_id"]: row for row in load_manifest(args.manifest)["scenes"] if row["source"] == "scannetpp"}
    missing = set(scene_ids) - scans.keys()
    if missing:
        raise ValueError(f"Use audited ScanNet++ scenes with 3D GS inputs. Missing scenes: {sorted(missing)}")
    store = Store(args.data_dir, materials_root=args.materials_root)
    if store.study_plan or store.sessions:
        raise ValueError("Choose a new study workspace when changing the study plan.")
    if any(scene["scene_id"] not in scene_ids for scene in store.scenes.values()):
        raise ValueError("The study workspace contains scenes outside the proposed plan.")
    rows = []
    for index, entry in enumerate(entries):
        practice = index < 4
        code = f"R{index+1:02d}" if practice else f"F{index-3:02d}"
        scene_set = "practice" if practice else SETS[(index - 4) // 4]
        rows.append(import_study_scene(store, entry, scans[entry["scene_id"]], args.ground_truth,
                                       args.descriptions, code, scene_set))
    store.source_scenes = copy.deepcopy(store.scenes)
    store.study_plan = build_plan(rows[:4], [rows[start:start+4] for start in range(4, 20, 4)])
    validate_materials(store)
    atomic_json(store.materials_root / "study_plan.json", store.study_plan)
    print("Prepared 20 scenes and 16 participant slots.")


def enable_collection(args):
    store = Store(args.data_dir, materials_root=args.materials_root)
    if not store.study_plan:
        raise ValueError("Prepare the study plan before enabling collection.")
    for row in store.study_plan["scenes"]:
        store.gaussian_asset(store.scenes[row["scene_key"]])
    plan_path = store.materials_root / "study_plan.json"
    baseline = read_json(plan_path)
    if (store.materials_root / "manual_material_review.json").exists() and not baseline.get("ready_for_formal_collection"):
        raise ValueError("Use the complete reviewed material bundle with its original study plan.")
    store.study_plan["ready_for_formal_collection"] = True
    validate_materials(store)
    if not baseline.get("ready_for_formal_collection"):
        baseline["ready_for_formal_collection"] = True
        atomic_json(plan_path, baseline)
    print("Formal collection is enabled.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    build = sub.add_parser("build")
    build.add_argument("--spec", type=Path, required=True)
    build.add_argument("--manifest", type=Path, required=True)
    build.add_argument("--ground-truth", type=Path, required=True)
    build.add_argument("--descriptions", type=Path, required=True)
    enable = sub.add_parser("enable-collection")
    for command in (build, enable):
        command.add_argument("--data-dir", type=Path, required=True)
        command.add_argument("--materials-root", type=Path)
    args = parser.parse_args()
    (prepare if args.action == "build" else enable_collection)(args)


if __name__ == "__main__":
    main()
