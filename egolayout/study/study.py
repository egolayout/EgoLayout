"""Study material integrity and scoring, separate from participant-facing routes."""
from collections import Counter
import hashlib
import itertools
import json
import math

def validate_materials(store):
    plan = store.study_plan
    assert plan and plan["version"]
    expected = {r["scene_key"] for r in plan["scenes"]}
    assert expected == set(store.scenes), "Only the 20 selected scene snapshots are allowed"
    for row in plan["scenes"]:
        scene = store.scenes[row["scene_key"]]
        assert len(scene["objects"]) == 4 and len(scene["image_names"]) == 3
        assert [o["id"] for o in scene["objects"]] == row["targets"]
        directory = store.root / "scenes" / scene["key"]
        hashes = scene["source_hashes"]
        structured = json.loads((directory / "source_structured.json").read_text())
        assert hashlib.sha256(json.dumps(structured, sort_keys=True).encode()).hexdigest() == hashes["structured_sha256"]
        assert structured["target"]["objects"] == store.source_scenes[scene["key"]]["objects"]
        assert hashlib.sha256(scene["description"].encode()).hexdigest() == hashes["description_sha256"]
        for i, digest in enumerate(hashes["image_sha256"]):
            assert hashlib.sha256((directory / f"image_{i}.bin").read_bytes()).hexdigest() == digest
        for name, digest in hashes.get("source_files_sha256", {}).items():
            assert hashlib.sha256((directory / "source_material" / name).read_bytes()).hexdigest() == digest
        frozen = [{"a": a["id"], "b": b["id"], "axis": axis,
                   "sign": 1 if a["position_code"][axis] > b["position_code"][axis] else -1}
                  for a, b in itertools.combinations(scene["objects"], 2)
                  for axis in ("x", "y", "z") if a["position_code"][axis] != b["position_code"][axis]]
        assert frozen == row["relations"] and frozen
    if plan.get("ready_for_formal_collection"):
        for row in plan["scenes"]:
            config, _ = store.gaussian_asset(store.scenes[row["scene_key"]])
            assert config["spherical_harmonics_degree"]==2
            assert len(config["transform"]["rotation"])==4
    from .reviewed_materials import load_review, apply_review
    review = load_review(store.materials_root)
    if review:
        assert hashlib.sha256((store.materials_root/"study_plan.json").read_bytes()).hexdigest() == review["base_study_plan_sha256"]
        for code, edit in review["scenes"].items():
            row = next(r for r in plan["scenes"] if r["code"] == code)
            assert hashlib.sha256((store.root/"scenes"/row["scene_key"]/"scene.json").read_bytes()).hexdigest() == edit["base_scene_sha256"]
        expected_scenes, expected_plan, revision = apply_review(store.source_scenes, store.source_study_plan, store.root, store.materials_root)
        assert expected_scenes == store.scenes and expected_plan == store.study_plan
        assert revision == store.material_revision
        for scene in store.scenes.values():
            display = store.description_display[scene["scene_id"]]
            assert display["material_review_sha256"] == scene["material_review_sha256"], "Regenerate reviewed descriptions."
            assert {item["object_id"] for item in display["orientations"]} == {o["id"] for o in scene["objects"] if o["heading_code"] is not None}
    from .task_protocol import bilingual_display
    for display in store.description_display.values():
        bilingual_display(display, store.materials_root)
    counts=Counter()
    for slot in plan["slots"]:
        schedule=slot["schedule"]
        assert len(schedule)==20 and len({t["scene_key"] for t in schedule})==20
        formal=[t for t in schedule if t["stage"]=="formal"]
        assert Counter(t["condition"] for t in formal)==Counter(A=4,B=4,C=4,D=4)
        for t in formal:
            assert t["scene_key"] in expected and t["time_limit_seconds"]==300
            counts[(t["scene_key"],t["condition"])]+=1
    assert len(counts)==64 and set(counts.values())=={4}

def score_trial(trial, reference, relations):
    """Missing placements score wrong relations; secondary errors are conditional."""
    from .task_protocol import protocol_for, task_targets
    targets = task_targets(trial, reference)
    answers={o["id"]:o for o in trial["objects"]}
    correct=0
    for rel in relations:
        a=answers[rel["a"]]["position_code"]; b=answers[rel["b"]]["position_code"]
        if a is None or b is None:
            continue
        delta=a[rel["axis"]]-b[rel["axis"]]
        correct += int((1 if delta>0 else -1 if delta<0 else 0)==rel["sign"])
    errors=[]; angles=[]; eligible=0; placed=0
    for target in targets:
        pred=answers[target["id"]]
        if pred["position_code"] is not None:
            placed+=1
            errors.extend(abs(pred["position_code"][a]-target["position_code"][a]) for a in ("x","y","z"))
        if target["heading_code"] is not None:
            eligible+=1
            if pred["heading_code"] is not None and pred["position_code"] is not None:
                g=target["heading_code"]; h=pred["heading_code"]
                dot=g["x"]*h["x"]+g["z"]*h["z"]
                cross=g["x"]*h["z"]-g["z"]*h["x"]
                # atan2 preserves exact zero for equal discrete headings.
                angles.append(math.degrees(math.atan2(abs(cross),dot)))
    return {"task_protocol": protocol_for(trial), "reference_object_id": trial.get("reference_object_id"),
            "provided_reference_count": int(trial.get("reference_object_id") is not None),
            "relation_accuracy":correct/len(relations),"correct_relations":correct,"relation_total":len(relations),
            "placed_count":placed,"target_count":len(targets),
            "position_mae_placed":sum(errors)/len(errors) if errors else None,
            "heading_error_placed_degrees":sum(angles)/len(angles) if angles else None,
            "heading_answered":len(angles),"heading_eligible":eligible,
            "elapsed_seconds":min(trial["elapsed_seconds"],trial["time_limit_seconds"]) if trial["time_limit_seconds"] is not None else trial["elapsed_seconds"],"timed_out":trial["timed_out"]}
