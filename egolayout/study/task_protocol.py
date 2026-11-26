"""Frozen task versions: preserve existing sessions when introducing an anchored task."""
import copy
import json

LEGACY_TASK_PROTOCOL = "four-targets-english-v1"
TASK_PROTOCOL = "one-reference-three-targets-bilingual-20261023-v1"
TRANSLATION_REVISION = "view1-description-zh-20261023-v1"


def protocol_for(record):
    version = record.get("task_protocol", LEGACY_TASK_PROTOCOL)
    if version not in {LEGACY_TASK_PROTOCOL, TASK_PROTOCOL}:
        raise ValueError("Unknown task protocol; do not reinterpret saved answers.")
    return version


def reference_object(scene, version):
    if version == LEGACY_TASK_PROTOCOL:
        return None
    if version != TASK_PROTOCOL:
        raise ValueError("Unknown task protocol.")
    # Squared Euclidean distance in the unchanged View-1 x/y/z grid.
    # Original target order breaks ties, so all conditions use the same anchor.
    return copy.deepcopy(min(scene["objects"], key=lambda obj: sum(
        obj["position_code"][axis] ** 2 for axis in ("x", "y", "z"))))


def task_targets(trial, reference):
    objects = reference["objects"]
    if protocol_for(trial) == LEGACY_TASK_PROTOCOL:
        return objects
    anchor_id = trial.get("reference_object_id")
    if anchor_id not in {obj["id"] for obj in objects}:
        raise ValueError("Anchored trial is missing its fixed reference object.")
    expected = [obj["id"] for obj in objects if obj["id"] != anchor_id]
    if trial.get("task_target_ids") != expected:
        raise ValueError("Anchored trial target IDs do not match its frozen reference.")
    return [obj for obj in objects if obj["id"] in expected]


def bilingual_display(display, materials_root):
    from .reviewed_materials import digest
    path = materials_root / "description_zh_v1.json"
    if not path.is_file():
        return display
    translations = json.loads(path.read_text(encoding="utf-8"))
    item = translations["scenes"][display["scene_code"]]
    if item["english_display_sha256"] != digest(display):
        raise ValueError("Chinese description does not match its frozen English source.")
    if {o["object_id"] for o in item["orientations"]} != {o["object_id"] for o in display["orientations"]}:
        raise ValueError("Chinese and English orientation targets do not match.")
    return {**copy.deepcopy(display), "translation_revision": translations["revision"],
            "zh": copy.deepcopy(item)}
