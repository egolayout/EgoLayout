"""Validated imports and authoritative trial transitions, independent of rendering."""

from __future__ import annotations

import copy
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from .schema import POSITION_VALUES, validate_prediction
from .task_protocol import LEGACY_TASK_PROTOCOL, protocol_for, reference_object


CONDITIONS = {"A": ["images"], "B": ["description"], "C": ["layout"], "D": ["gaussian"]}
ADJUSTMENTS = {"place", "move", "elevate", "rotate", "remove"}
HEADINGS = [(0, 0, 1), (1, 0, 1), (1, 0, 0), (1, 0, -1), (0, 0, -1), (-1, 0, -1), (-1, 0, 0), (-1, 0, 1)]


def utc(value: float) -> str:
    return datetime.fromtimestamp(value, timezone.utc).isoformat()


def validate_scene(structured: Any, targets: Any, image_names: list[str], description: str) -> dict:
    if not isinstance(structured, dict):
        raise ValueError("Structured JSON must be a EgoLayout ground-truth document or an objects envelope.")
    objects = structured.get("target", structured)
    errors = validate_prediction(objects, len(image_names))
    if errors:
        raise ValueError("Invalid EgoLayout object schema: " + "; ".join(errors[:5]))
    if not 2 <= len(image_names) <= 3 or len(set(image_names)) != len(image_names):
        raise ValueError("Choose two or three different ordered images.")
    if structured.get("images") and structured["images"] != image_names:
        raise ValueError("View order / filenames do not match the ground-truth images field.")
    if not isinstance(description, str) or not description.strip():
        raise ValueError("An audited description is required.")
    if len(description) > 40000:
        raise ValueError("Description is too long.")
    if targets is None:
        targets = structured.get("evaluation_query", {}).get("objects")
    if isinstance(targets, dict):
        targets = targets.get("evaluation_query", targets)
        targets = targets.get("objects") if isinstance(targets, dict) else targets
    if targets is None:
        targets = objects["objects"]
    if not isinstance(targets, list) or not 1 <= len(targets) <= 32:
        raise ValueError("Target list must contain 1-32 ID/label entries.")
    query = [{"id": item.get("id"), "label": item.get("label")} for item in targets if isinstance(item, dict)]
    expected = [{"id": item["id"], "label": item["label"]} for item in objects["objects"]]
    if query != expected:
        raise ValueError("Target IDs, labels and order must match structured target.objects exactly.")
    for item in objects["objects"]:
        if any(type(item["size_code"][axis]) is not int for axis in ("w", "h", "d")):
            raise ValueError("Locked sizes require all three size_code values (1, 2, or 3).")
        if any(type(item["position_code"][axis]) is not int for axis in ("x", "y", "z")):
            raise ValueError("position_code must contain integers from -2 to 2.")
    axes = structured.get("coordinate_frame", {}).get("axes")
    if axes and axes != {"x": "View 1 right", "y": "opposite gravity", "z": "View 1 horizontal forward"}:
        raise ValueError("Use the EgoLayout View-1 frame (+Y up), not the pipeline +Y-down world frame.")
    return {"objects": copy.deepcopy(objects["objects"]), "query": query, "description": description.strip(), "image_names": image_names}


def descriptors(scene: dict) -> list[dict]:
    return [{"id": obj["id"], "label": obj["label"], "size_code": copy.deepcopy(obj["size_code"]),
             "heading_required": obj["heading_code"] is not None} for obj in scene["objects"]]


def empty_answers(scene: dict) -> list[dict]:
    return [{"id": obj["id"], "label": obj["label"], "size_code": copy.deepcopy(obj["size_code"]),
             "position_code": None, "heading_code": None} for obj in scene["objects"]]


def initial_answers(scene: dict, reference_id: str | None = None) -> list[dict]:
    answers = empty_answers(scene)
    if reference_id:
        target = next(obj for obj in scene["objects"] if obj["id"] == reference_id)
        answer = next(obj for obj in answers if obj["id"] == reference_id)
        answer["position_code"] = copy.deepcopy(target["position_code"])
        answer["heading_code"] = copy.deepcopy(target["heading_code"])
    return answers


def new_trial(spec: dict, scene: dict, *, task_protocol: str = LEGACY_TASK_PROTOCOL) -> dict:
    from .reviewed_materials import reference_snapshot
    reference = reference_snapshot(scene)
    anchor = reference_object(scene, task_protocol)
    anchor_id = anchor["id"] if anchor else None
    return {"task_protocol": task_protocol, "reference_object_id": anchor_id, "reference_object": anchor,
            "task_target_ids": [obj["id"] for obj in scene["objects"] if obj["id"] != anchor_id],"material_revision": reference["material_revision"], "reference_snapshot": reference,
            "trial_id": uuid.uuid4().hex, **spec, "phase": "ready", "revision": 0,
            "started_at": None, "ended_at": None, "started_epoch": None, "deadline_epoch": None,
            "timed_out": False, "objects": initial_answers(scene, anchor_id), "selected_id": None,
            "reference_tab": CONDITIONS[spec["condition"]][0], "reference_image": 0, "image_zoom_open": False,
            "history": [], "events": [], "counts": {"adjustments": 0, "undo": 0, "reset": 0, "reference_switches": 0}}


def event(trial: dict, kind: str, data: dict, now: float, event_id: str | None = None) -> None:
    start = trial["started_epoch"]
    trial["events"].append({"event_id": event_id or uuid.uuid4().hex, "type": kind, "at": utc(now),
                            "elapsed_ms": round((now - start) * 1000) if start else 0,
                            "data": copy.deepcopy(data)})
    trial["revision"] += 1


def finish(trial: dict, now: float, timed_out: bool, event_id: str | None = None) -> None:
    trial["phase"] = "completed"
    trial["timed_out"] = timed_out
    trial["ended_at"] = utc(now)
    trial["elapsed_seconds"] = round(now - trial["started_epoch"], 3)
    trial["image_zoom_open"] = False
    event(trial, "timeout" if timed_out else "submit", {}, now, event_id)


def expire(trial: dict, now: float) -> bool:
    if trial["phase"] == "active" and trial["deadline_epoch"] is not None and now >= trial["deadline_epoch"]:
        finish(trial, trial["deadline_epoch"], True)
        return True
    return False


def change_trial(trial: dict, scene: dict, request: dict, now: float | None = None) -> bool:
    now = time.time() if now is None else now
    if expire(trial, now):
        return True
    identity = request.get("event_id")
    if not isinstance(identity, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{8,80}", identity):
        raise ValueError("Missing or invalid event ID.")
    if any(item["event_id"] == identity for item in trial["events"]):
        return False
    if request.get("trial_id") != trial["trial_id"] or request.get("revision") != trial["revision"]:
        raise ValueError("STALE: trial changed; reload the saved state.")
    kind = request.get("type")
    data = request.get("data", {})
    if not isinstance(data, dict):
        raise ValueError("Event data must be an object.")
    if kind == "start":
        if trial["phase"] != "ready":
            raise ValueError("Trial has already started.")
        trial.update(phase="active", started_at=utc(now), started_epoch=now, deadline_epoch=now + trial["time_limit_seconds"] if trial["time_limit_seconds"] is not None else None)
        event(trial, "start", {}, now, identity)
        return True
    if trial["phase"] != "active":
        raise ValueError("Trial is not active; answers are locked.")
    if kind == "submit":
        finish(trial, now, False, identity)
        return True
    if kind in ADJUSTMENTS:
        obj = next((obj for obj in trial["objects"] if obj["id"] == data.get("id")), None)
        if obj is None:
            raise ValueError("Unknown target ID.")
        if obj["id"] == trial.get("reference_object_id"):
            raise ValueError("The preplaced reference object is fixed and cannot be changed or removed.")
        before = copy.deepcopy(obj)
        after = copy.deepcopy(obj)
        target = next(obj for obj in scene["objects"] if obj["id"] == after["id"])
        if kind == "place":
            if after["position_code"] is not None:
                raise ValueError("Object is already placed.")
            after["position_code"] = {"x": 0, "y": 0, "z": 0}
            after["heading_code"] = {"x": 0, "y": 0, "z": 1} if target["heading_code"] is not None else None
        elif after["position_code"] is None:
            raise ValueError("Place this object first.")
        elif kind == "move":
            position = data.get("position_code")
            if not isinstance(position, dict) or set(position) != {"x", "y", "z"} or any(type(v) is not int or v not in POSITION_VALUES for v in position.values()):
                raise ValueError("Position must snap to integers in [-2, 2].")
            if position["y"] != after["position_code"]["y"]:
                raise ValueError("Horizontal dragging cannot change elevation.")
            after["position_code"] = position
        elif kind in {"elevate", "rotate"}:
            delta = data.get("delta")
            if type(delta) is not int or delta not in {-1, 1}:
                raise ValueError("Adjustment must be one step.")
            if kind == "elevate":
                after["position_code"]["y"] = max(-2, min(2, after["position_code"]["y"] + delta))
            else:
                if target["heading_code"] is None:
                    raise ValueError("This object has no eligible heading.")
                current = tuple(after["heading_code"][a] for a in ("x", "y", "z"))
                heading = HEADINGS[(HEADINGS.index(current) + delta) % len(HEADINGS)]
                after["heading_code"] = dict(zip(("x", "y", "z"), heading))
        elif kind == "remove":
            after.update(position_code=None, heading_code=None)
        if before == after:
            return False
        trial["history"].append(copy.deepcopy(trial["objects"]))
        obj.update(after)
        trial["selected_id"] = obj["id"]
        trial["counts"]["adjustments"] += 1
        event(trial, kind, {"id": obj["id"], "before": before, "after": after}, now, identity)
    elif kind == "undo":
        if not trial["history"]:
            return False
        trial["objects"] = trial["history"].pop()
        trial["counts"]["undo"] += 1
        event(trial, kind, {"objects": trial["objects"]}, now, identity)
    elif kind == "reset":
        before = copy.deepcopy(trial["objects"])
        trial["history"].append(before)
        trial["objects"] = initial_answers(scene, trial.get("reference_object_id"))
        trial["selected_id"] = None
        trial["counts"]["reset"] += 1
        event(trial, kind, {"before": before, "objects": trial["objects"]}, now, identity)
    elif kind == "select":
        if data.get("id") not in [None, *[obj["id"] for obj in scene["objects"]]]:
            raise ValueError("Unknown target ID.")
        trial["selected_id"] = data.get("id")
        event(trial, kind, {"id": trial["selected_id"]}, now, identity)
    elif kind in {"reference_tab", "reference_image", "image_zoom"}:
        if kind in {"reference_image", "image_zoom"} and "images" not in CONDITIONS[trial["condition"]]:
            raise PermissionError("Images are unavailable in this reference condition.")
        if kind == "reference_tab":
            if data.get("tab") not in CONDITIONS[trial["condition"]]:
                raise ValueError("Reference information is not allowed in this condition.")
            trial["reference_tab"] = data["tab"]
            data = {"tab": data["tab"]}
        elif kind == "reference_image":
            index = data.get("index")
            if type(index) is not int or index not in range(len(scene["image_names"])):
                raise ValueError("Unknown view.")
            trial["reference_image"] = index
            data = {"index": index, "view": index + 1}
        else:
            if type(data.get("open")) is not bool:
                raise ValueError("Invalid zoom state.")
            trial["image_zoom_open"] = data["open"]
            data = {"open": data["open"], "view": trial["reference_image"] + 1}
        trial["counts"]["reference_switches"] += 1
        event(trial, kind, data, now, identity)
    elif kind in {"page_visibility", "camera_reset", "camera_change", "reload"}:
        # These records describe interaction only, never scores or subjective ratings.
        event(trial, kind, {k: v for k, v in data.items() if k in {"visible", "view"}}, now, identity)
    else:
        raise ValueError("Unsupported event.")
    return True


def placement_order(trial: dict) -> list[str]:
    """Oldest to newest placement, restored by undo and recoverable after reload.

    Replay existing events rather than adding scoring fields to answer objects.
    Every successful adjustment/reset pushes one undo snapshot in change_trial.
    """
    order, history = [], []
    for item in trial["events"]:
        kind, identifier = item["type"], item["data"].get("id")
        if kind in ADJUSTMENTS or kind == "reset":
            history.append(order[:])
            if kind == "reset":
                order = []
            elif kind in {"place", "remove"}:
                order = [key for key in order if key != identifier]
                if kind == "place":
                    order.append(identifier)
        elif kind == "undo" and history:
            order = history.pop()
    placed = [obj["id"] for obj in trial["objects"] if obj["position_code"] is not None]
    return [key for key in placed if key not in order] + [key for key in order if key in placed]


def feedback_status(session: dict) -> dict:
    """Final preference follows all trials and all required block questionnaires."""
    required = {str(spec["block"]) for spec in session["schedule"]
                if spec.get("stage") == "formal" and spec.get("within_block") == 4}
    complete = (session["mode"] == "formal"
                and session["index"] + 1 == len(session["schedule"])
                and session["current"]["phase"] == "completed"
                and len(session["records"]) == len(session["schedule"]))
    return {"available": complete and required.issubset(session.get("block_ratings", {})),
            "submitted": bool(session.get("feedback"))}


def public_trial(session: dict, now: float) -> dict:
    trial = session["current"]
    return {"session_id": session["session_id"], "participant_id": session["participant_id"], "mode": session["mode"],
            "trial_number": session["index"] + 1, "trial_total": len(session["schedule"]), "server_epoch": now,
            "task_protocol": protocol_for(trial),
            "stage": trial.get("stage", "preview"), "block": trial.get("block", 0),
            "stage_number": sum(s.get("stage") == trial.get("stage") for s in session["schedule"][:session["index"] + 1]),
            "stage_total": sum(s.get("stage") == trial.get("stage") for s in session["schedule"]),
            "block_start": trial.get("within_block") == 1,
            "block_end": trial.get("stage") == "formal" and trial.get("within_block") == 4,
            "block_rated": str(trial.get("block")) in session.get("block_ratings", {}),
            "condition": trial["condition"] if session["mode"] == "preview" else None,
            "trial": {key: copy.deepcopy(trial.get(key)) for key in ["trial_id", "phase", "revision", "started_at", "ended_at", "timed_out", "deadline_epoch", "time_limit_seconds", "objects", "selected_id", "reference_tab", "reference_image", "image_zoom_open", "task_protocol", "reference_object_id", "reference_object", "task_target_ids"] if trial["phase"] != "ready" or key not in {"objects", "selected_id"}},
            "placement_order": placement_order(trial) if trial["phase"] != "ready" else [],
            "feedback_status": feedback_status(session),
            "can_undo": bool(trial["history"]) and trial["phase"] == "active", "saved_trials": len(session["records"])}
