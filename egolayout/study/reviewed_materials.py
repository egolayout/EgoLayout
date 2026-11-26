"""Apply audited study edits while retaining the immutable imported snapshots."""
from pathlib import Path
import copy
import hashlib
import itertools
import json

BASELINE_REVISION = "2026-10-22-view1-descriptions"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def relations(objects):
    return [{"a": a["id"], "b": b["id"], "axis": axis,
             "sign": 1 if a["position_code"][axis] > b["position_code"][axis] else -1}
            for a, b in itertools.combinations(objects, 2) for axis in ("x", "y", "z")
            if a["position_code"][axis] != b["position_code"][axis]]


def load_review(materials_root):
    path = materials_root / "manual_material_review.json"
    return json.loads(path.read_text()) if path.exists() else None


def identity_mapping(row, directory, review, materials_root):
    archive = json.loads((directory / "source_material/description_objects.json").read_text())
    originals = {obj["id"]: copy.deepcopy(obj) for obj in archive["objects"]}
    edit = (review or {}).get("scenes", {}).get(row["code"], {})
    for source_id, relative in edit.get("additional_sources", {}).items():
        originals[source_id] = json.loads((materials_root / relative).read_text())
    mapping = {target_id: originals[source_id] for source_id, target_id in row["target_id_map"].items()}
    for target_id, fields in edit.get("overrides", {}).items():
        if "label" in fields:
            mapping[target_id]["archived_display_name"] = mapping[target_id]["display_name"]
            mapping[target_id]["label"] = fields["label"]
            mapping[target_id]["display_name"] = edit["target_aliases"][target_id]
    return mapping


def apply_review(source_scenes, source_plan, data_root, materials_root):
    review = load_review(materials_root)
    if not review or not source_plan:
        return copy.deepcopy(source_scenes), copy.deepcopy(source_plan), BASELINE_REVISION
    scenes, plan = copy.deepcopy(source_scenes), copy.deepcopy(source_plan)
    revision = review["revision"]
    review_hash = digest(review)
    for row in plan["scenes"]:
        scene = scenes[row["scene_key"]]
        edit = review["scenes"].get(row["code"], {})
        source_ids = edit.get("source_targets", row["source_targets"])
        row["source_targets"] = source_ids
        row["target_id_map"] = dict(zip(source_ids, row["targets"]))
        mapping = identity_mapping(row, Path(data_root) / "scenes" / row["scene_key"], review, materials_root)
        objects = []
        for old in scene["objects"]:
            obj = copy.deepcopy(mapping[old["id"]]["target"])
            obj["id"] = old["id"]
            for key, value in edit.get("overrides", {}).get(old["id"], {}).items():
                if isinstance(value, dict) and isinstance(obj.get(key), dict):
                    obj[key].update(value)
                else:
                    obj[key] = copy.deepcopy(value)
            objects.append(obj)
        scene["objects"] = objects
        scene["query"] = [{"id": obj["id"], "label": obj["label"]} for obj in objects]
        scene["material_revision"] = revision
        scene["material_review_sha256"] = review_hash
        row["labels"] = [obj["label"] for obj in objects]
        row["eligible_headings"] = sum(obj["heading_code"] is not None for obj in objects)
        row["relations"] = relations(objects)
        row["relation_count"] = len(row["relations"])
        row["target_aliases"] = {**row.get("target_aliases", {}), **edit.get("target_aliases", {})}
        if edit.get("reason"):
            row["reason"] = edit["reason"]
        row["material_revision"] = revision
    plan["material_revision"] = revision
    plan["material_review_sha256"] = review_hash
    return scenes, plan, revision


def reference_snapshot(scene):
    value = {"objects": copy.deepcopy(scene["objects"]), "relations": relations(scene["objects"]),
             "material_revision": scene.get("material_revision", BASELINE_REVISION),
             "material_review_sha256": scene.get("material_review_sha256"),
             "source_hashes": copy.deepcopy(scene["source_hashes"])}
    value["sha256"] = digest(value)
    return value
