"""Local experiment server. Participant routes expose condition-filtered materials only."""

from __future__ import annotations

import argparse
import base64
import copy
import csv
import hashlib
import io
import json
import mimetypes
import re
import secrets
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image

from .configuration import DEFAULT_LIMITS, RATING_KEYS, RATING_SCHEMA, UI_REVISION, validate_limits
from .domain import CONDITIONS, change_trial, descriptors, expire, feedback_status, new_trial, public_trial, utc, validate_scene
from .reviewed_materials import BASELINE_REVISION, apply_review
from .task_protocol import LEGACY_TASK_PROTOCOL, TASK_PROTOCOL, bilingual_display, protocol_for

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
THREE = ROOT / "vendor"


def atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


class Store:
    def __init__(self, root: Path, *, materials_root: Path | None = None):
        self.task_protocol = TASK_PROTOCOL
        self.root = root.resolve()
        self.materials_root = (materials_root or root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        token_file = self.root / "researcher_token.txt"
        if not token_file.exists():
            token_file.write_text(secrets.token_urlsafe(32))
            token_file.chmod(0o600)
        self.admin_token = token_file.read_text().strip()
        self.sessions = {p.stem: json.loads(p.read_text()) for p in (self.root / "sessions").glob("*.json")}
        self.scenes = {p.parent.name: json.loads(p.read_text()) for p in (self.root / "scenes").glob("*/scene.json")}
        report_path = self.root / "material_import.json"
        self.material_report = json.loads(report_path.read_text()) if report_path.exists() else None
        plan_path = self.materials_root / "study_plan.json"
        self.study_plan = json.loads(plan_path.read_text()) if plan_path.exists() else None
        settings_path = self.root / "slot_settings.json"
        self.slot_settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
        display_path = self.materials_root / "description_display.json"
        self.description_display = json.loads(display_path.read_text())["scenes"] if display_path.exists() else {}
        legacy_path = self.materials_root / "description_display_legacy.json"
        self.source_description_display = json.loads(legacy_path.read_text())["scenes"] if legacy_path.exists() else self.description_display
        self.material_history = {entry["revision"]: entry for path in (self.materials_root / "material_history").glob("*.json")
                                 for entry in [json.loads(path.read_text())]}
        self.source_scenes = copy.deepcopy(self.scenes)
        self.source_study_plan = copy.deepcopy(self.study_plan)
        self.scenes, self.study_plan, self.material_revision = apply_review(
            self.source_scenes, self.source_study_plan, self.root, self.materials_root
        )

    def scenes_for_revision(self, revision: str) -> dict:
        if revision == self.material_revision:
            return self.scenes
        if revision == BASELINE_REVISION:
            return self.source_scenes
        if revision in self.material_history:
            return self.material_history[revision]["scenes"]
        raise ValueError("Unknown material revision; preserve its saved reference.")

    def scene_for_trial(self, trial: dict) -> dict:
        return self.scenes_for_revision(trial.get("material_revision", BASELINE_REVISION))[trial["scene_key"]]

    def row_for_trial(self, trial: dict) -> dict:
        revision = trial.get("material_revision", BASELINE_REVISION)
        if revision == self.material_revision:
            plan = self.study_plan
        elif revision == BASELINE_REVISION:
            plan = self.source_study_plan
        else:
            plan = self.material_history[revision]["study_plan"]
        return next((row for row in (plan or {}).get("scenes", []) if row["scene_key"] == trial["scene_key"]), {})

    def display_for_trial(self, trial: dict) -> dict | None:
        revision = trial.get("material_revision", BASELINE_REVISION)
        if revision == self.material_revision:
            source = self.description_display
        elif revision == BASELINE_REVISION:
            source = self.source_description_display
        else:
            source = self.material_history[revision]["description_display"]
        display = source.get(self.scene_for_trial(trial)["scene_id"])
        return bilingual_display(display, self.materials_root) if display and protocol_for(trial) == TASK_PROTOCOL else display

    def import_scene(self, data: dict, *, source_files: dict[str, bytes] | None = None, material_set: str | None = None) -> dict:
        scene_id = data.get("scene_id", "")
        if not isinstance(scene_id, str) or not scene_id or len(scene_id) > 120 or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in scene_id):
            raise ValueError("Use a scene ID containing only letters, numbers, _ or -.")
        if isinstance(data.get("structured"), dict) and data["structured"].get("scene_id") not in {None, scene_id}:
            raise ValueError("Scene ID does not match the ground-truth scene_id.")
        images = data.get("images", [])
        if not isinstance(images, list) or not 2 <= len(images) <= 3:
            raise ValueError("Two or three images are required.")
        if any(not isinstance(item, dict) or not isinstance(item.get("name"), str) or not isinstance(item.get("data"), str) for item in images):
            raise ValueError("Each image must include a filename and base64 data.")
        names = [item.get("name", "") for item in images]
        if any(not name or Path(name).name != name or name in {".", ".."} for name in names):
            raise ValueError("Invalid image filenames.")
        validated = validate_scene(data.get("structured"), data.get("targets"), names, data.get("description"))
        raw_images = []
        media = []
        for item in images:
            blob = base64.b64decode(item["data"], validate=True)
            if len(blob) > 12 * 1024 * 1024:
                raise ValueError("Each image must be smaller than 12 MB.")
            with Image.open(io.BytesIO(blob)) as image:
                if image.format not in {"JPEG", "PNG"} or image.width * image.height > 30_000_000:
                    raise ValueError("Use JPEG or PNG RGB photographs up to 30 megapixels.")
                media.append("image/jpeg" if image.format == "JPEG" else "image/png")
                image.verify()
            raw_images.append(blob)
        source_hashes = {"structured_sha256": hashlib.sha256(json.dumps(data["structured"], sort_keys=True).encode()).hexdigest(),
                         "description_sha256": hashlib.sha256(validated["description"].encode()).hexdigest(),
                         "image_sha256": [hashlib.sha256(blob).hexdigest() for blob in raw_images]}
        if source_files:
            if any(Path(name).name != name or name in {".", "..", ""} for name in source_files):
                raise ValueError("Invalid source archive filenames.")
            source_hashes["source_files_sha256"] = {name: hashlib.sha256(raw).hexdigest() for name, raw in source_files.items()}
            source_hashes["material_set"] = material_set
        digest = hashlib.sha256(json.dumps(source_hashes, sort_keys=True).encode()).hexdigest()[:12]
        key = scene_id + "_" + digest
        scene = {**validated, "key": key, "scene_id": scene_id, "title": str(data.get("title") or scene_id)[:160],
                 "source_hashes": source_hashes, "image_media_types": media,
                 "coordinate_frame": data["structured"].get("coordinate_frame"),
                 "coding_policy": data["structured"].get("coding_policy")}
        if material_set:
            scene["material_set"] = material_set
        directory = self.root / "scenes" / key
        if key in self.scenes:
            # A completed snapshot is immutable, including when the source package is reimported.
            previous = self.scenes[key]
            for name in ("source_hashes", "objects", "description", "image_names"):
                if previous[name] != scene[name]:
                    raise ValueError(f"Stored material changed unexpectedly: {key}/{name}")
            if json.loads((directory / "source_structured.json").read_text()) != data["structured"]:
                raise ValueError(f"Stored structured source changed unexpectedly: {key}")
            for index, blob in enumerate(raw_images):
                if (directory / f"image_{index}.bin").read_bytes() != blob:
                    raise ValueError(f"Stored image changed unexpectedly: {key}/{index}")
            for name, blob in (source_files or {}).items():
                if (directory / "source_material" / name).read_bytes() != blob:
                    raise ValueError(f"Stored source file changed unexpectedly: {key}/{name}")
            return self.scene_summary(previous)
        directory.mkdir(parents=True, exist_ok=True)
        for index, blob in enumerate(raw_images):
            (directory / f"image_{index}.bin").write_bytes(blob)
        atomic_json(directory / "source_structured.json", data["structured"])
        if source_files:
            archive = directory / "source_material"
            archive.mkdir(exist_ok=True)
            for name, raw in source_files.items():
                (archive / name).write_bytes(raw)
        atomic_json(directory / "scene.json", scene)
        self.scenes[key] = scene
        return self.scene_summary(scene)

    def catalog(self) -> dict:
        keys = (self.material_report or {}).get("scene_keys", [])
        keys = [key for key in keys if key in self.scenes]
        default = keys[0] if keys else next(iter(self.scenes), None)
        return {"task_protocol": self.task_protocol, "study_plan": self.study_plan, "slot_settings": {s["participant"]: self.limits_for_slot(s["participant"]) for s in (self.study_plan or {}).get("slots", [])}, "scenes": [self.scene_summary(scene) for scene in self.scenes.values()],
                "default_scene_key": default, "default_scene_keys": keys,
                "material_counts": {name: (self.material_report or {}).get(name, 0) for name in ("scenes", "objects", "images")},
                "sessions": [{"session_id": item["session_id"], "participant_id": item["participant_id"], "mode": item["mode"],
                              "completed": len(item["records"]), "total": len(item["schedule"]), "created_at": item["created_at"],
                              "task_protocol": item.get("task_protocol", LEGACY_TASK_PROTOCOL),
                              "study_slot": item.get("study_slot"), "feedback": item.get("feedback"), "schedule": item["schedule"], "index": item["index"], "phase": item["current"]["phase"],
                              "formal_completed": sum(r.get("stage") == "formal" for r in item["records"])}
                             for item in self.sessions.values()]}

    @staticmethod
    def scene_summary(scene: dict) -> dict:
        return {"key": scene["key"], "scene_id": scene["scene_id"], "title": scene["title"], "num_views": len(scene["image_names"]),
                "num_targets": len(scene["objects"]), "material_set": scene.get("material_set")}

    def limits_for_slot(self, slot_id: str) -> dict:
        if slot_id in self.slot_settings:
            return copy.deepcopy(self.slot_settings[slot_id])
        existing = next((s for s in self.sessions.values() if s.get("study_slot") == slot_id and s["mode"] == "formal"), None)
        limits = dict(DEFAULT_LIMITS)
        if existing:
            # Existing links retain their original timing until explicitly edited.
            for spec in existing["schedule"]:
                limits["practice" if spec.get("stage") == "practice" else spec["condition"]] = spec["time_limit_seconds"]
        return limits

    def set_slot_limits(self, payload: dict) -> dict:
        slot_id = payload.get("study_slot")
        if not any(s["participant"] == slot_id for s in (self.study_plan or {}).get("slots", [])):
            raise ValueError("Choose a planned participant slot P01–P16.")
        limits = validate_limits(payload.get("time_limits"))
        self.slot_settings[slot_id] = limits
        atomic_json(self.root / "slot_settings.json", self.slot_settings)
        updated = preserved = 0
        for session in self.sessions.values():
            if session.get("study_slot") != slot_id or session["mode"] != "formal":
                continue
            for i, spec in enumerate(session["schedule"]):
                if i < session["index"] or (i == session["index"] and session["current"]["phase"] != "ready"):
                    preserved += 1
                    continue
                spec["time_limit_seconds"] = limits["practice" if spec.get("stage") == "practice" else spec["condition"]]
                updated += 1
            if session["current"]["phase"] == "ready":
                session["current"]["time_limit_seconds"] = session["schedule"][session["index"]]["time_limit_seconds"]
            session.setdefault("configuration_changes", []).append({"at": utc(time.time()), "time_limits": limits,
                                                                   "updated_unstarted_trials": updated, "ui_revision": UI_REVISION})
            self.save(session)
        return {"saved": True, "time_limits": limits, "updated": updated, "preserved": preserved}

    def create(self, payload: dict) -> dict:
        if payload.get("mode", "formal") == "formal":
            if not self.study_plan:
                raise ValueError("Prepare the study plan before creating formal sessions.")
            slot_id = payload.get("study_slot")
            slot = next((s for s in self.study_plan["slots"] if s["participant"] == slot_id), None)
            if slot is None:
                raise ValueError("Choose a planned participant slot P01-P16.")
            existing = next((s for s in self.sessions.values() if s.get("study_slot") == slot_id and s["mode"] == "formal"), None)
            if "time_limits" in payload:
                self.set_slot_limits(payload)
            if existing:
                return existing
            if not self.study_plan.get("ready_for_formal_collection"):
                raise ValueError("The four-condition material package is not ready. Check the researcher readiness report.")
            limits = self.limits_for_slot(slot_id)
            schedule = copy.deepcopy(slot["schedule"])
            for spec in schedule:
                spec["time_limit_seconds"] = limits["practice" if spec["stage"] == "practice" else spec["condition"]]
            return self._create({"mode": "formal", "study_slot": slot_id, "schedule": schedule})
        return self._create(payload)

    def feedback(self, payload: dict, *, participant: bool = False) -> dict:
        session = self.get(payload.get("session_id", ""))
        if session["mode"] != "formal" or len(session["records"]) != len(session["schedule"]):
            raise ValueError("Record feedback only after the full study session.")
        if participant and not feedback_status(session)["available"]:
            raise ValueError("Complete every placement trial and block questionnaire before submitting feedback.")
        ranking = payload.get("ranking")
        required = participant or bool(session.get("feedback", {}).get("ranking_required")) or payload.get("ranking_required") is True
        valid_ranking = (isinstance(ranking, list) and len(ranking) == 4
                         and all(isinstance(item, str) for item in ranking)
                         and set(ranking) == set(CONDITIONS))
        if required and not valid_ranking:
            raise ValueError("Rank all four conditions exactly once, from first to fourth.")
        if ranking is not None and not valid_ranking:
            raise ValueError("Ranking must contain A, B, C, D exactly once, or be omitted.")
        preference = ranking[0] if required else payload.get("preference")
        reason = payload.get("reason", "")
        if preference not in {"A", "B", "C", "D", "tie", "decline"} or not isinstance(reason, str) or len(reason) > 2000:
            raise ValueError("Choose A/B/C/D, no preference, or decline; keep the reason within 2000 characters.")
        if participant and not reason.strip():
            raise ValueError("Briefly explain your ranking.")
        if participant and session.get("feedback"):
            # A retry after a lost response cannot overwrite a saved answer.
            return {"saved": True}
        session["feedback"] = {"preference": preference, "ranking": ranking,
                               "reason": reason.strip(), "recorded_at": utc(time.time()),
                               "source": "participant" if participant else "researcher"}
        if required:
            session["feedback"]["ranking_required"] = True
        self.save(session)
        return {"saved": True}

    def delete_session(self, payload: dict) -> dict:
        identifier = payload.get("session_id", "")
        session = self.sessions.get(identifier)
        if session is None:
            raise KeyError("Unknown experiment record.")
        # Move the complete snapshot out of active storage. Neither catalog nor
        # analysis loads this private recovery directory.
        archive = self.root / "deleted-sessions"
        archive.mkdir(mode=0o700, exist_ok=True)
        archive.chmod(0o700)
        path = self.root / "sessions" / (identifier + ".json")
        archived = archive / (identifier + "-" + str(time.time_ns()) + ".json")
        path.replace(archived)
        archived.chmod(0o600)
        del self.sessions[identifier]
        slot = session.get("study_slot") if session["mode"] == "formal" else None
        if slot:
            self.slot_settings.pop(slot, None)
            atomic_json(self.root / "slot_settings.json", self.slot_settings)
        return {"deleted": True, "session_id": identifier, "released_slot": slot,
                "slot_limits_reset": bool(slot)}

    def delete_feedback(self, payload: dict) -> dict:
        session = self.sessions.get(payload.get("session_id", ""))
        if session is None:
            raise KeyError("Unknown experiment record.")
        previous = session.get("feedback")
        if previous:
            archive = self.root / "deleted-feedback"
            archive.mkdir(mode=0o700, exist_ok=True)
            archive.chmod(0o700)
            path = archive / (session["session_id"] + "-" + str(time.time_ns()) + ".json")
            atomic_json(path, {"session_id": session["session_id"], "deleted_at": utc(time.time()),
                               "feedback": previous})
            path.chmod(0o600)
            session.pop("feedback")
            self.save(session)
        return {"deleted": bool(previous), "session_id": session["session_id"]}

    def _create(self, payload: dict) -> dict:
        mode = payload.get("mode", "formal")
        if mode not in {"formal", "preview"}:
            raise ValueError("Unknown experiment mode.")
        schedule = payload.get("schedule", [])
        if not isinstance(schedule, list) or not 1 <= len(schedule) <= 300:
            raise ValueError("Configure at least one trial (maximum 300).")
        specs = []
        for spec in schedule:
            scene = self.scenes.get(spec.get("scene_key"))
            condition = spec.get("condition")
            limit = spec.get("time_limit_seconds")
            if scene is None or condition not in CONDITIONS or (limit is not None and (type(limit) is not int or not 1 <= limit <= 7200)):
                raise ValueError("Invalid scene, condition or time limit (null or 1–7200 seconds).")
            specs.append({"scene_key": scene["key"], "scene_id": scene["scene_id"], "condition": condition, "time_limit_seconds": limit,
                          **{k: spec[k] for k in ("stage", "block", "scene_set", "scene_code", "within_block") if k in spec}})
        identifier = uuid.uuid4().hex
        session = {"session_id": identifier, "participant_id": payload.get("study_slot") or "DEMO_" + secrets.token_hex(4).upper(),
                   "study_slot": payload.get("study_slot"),
                   "study_version": (self.study_plan or {}).get("version"), "ui_revision": UI_REVISION,
                   "material_revision": self.material_revision, "task_protocol": self.task_protocol,
                   "created_at": utc(time.time()), "mode": mode, "schedule": specs, "index": 0,
                   "current": new_trial(specs[0], self.scenes[specs[0]["scene_key"]], task_protocol=self.task_protocol), "records": [], "preview_restarts": []}
        self.sessions[identifier] = session
        self.save(session)
        return session

    def save(self, session: dict) -> None:
        trial = session["current"]
        if trial["phase"] == "completed" and not any(item["trial_id"] == trial["trial_id"] for item in session["records"]):
            record = copy.deepcopy(trial)
            record.pop("history")
            record["trial_number"] = session["index"] + 1
            scene = self.scene_for_trial(trial)
            record["input_hashes"] = scene["source_hashes"]
            record["material_set"] = scene.get("material_set")
            record["representation"] = {"schema": "EgoLayout position_code/size_code/heading_code", "position_snap": [-2, -1, 0, 1, 2],
                                        "axes": {"x": "View 1 right", "y": "opposite gravity", "z": "View 1 horizontal forward"},
                                        "origin": "common visible scene region (EgoLayout)", "reference_half_extent_per_size_level": 0.18,
                                        "answer_renderer": "uniform-category-icon-markers-v1", "answer_size_encodes_gt": False}
            record["ui_revision"] = UI_REVISION
            display = self.display_for_trial(trial)
            if trial["condition"] == "B" and display:
                record["description_display"] = copy.deepcopy(display)
            reference_id = record.get("reference_object_id")
            record["placed_count"] = sum(obj["position_code"] is not None for obj in record["objects"] if obj["id"] != reference_id)
            record["provided_reference_count"] = int(reference_id is not None)
            session["records"].append(record)
        atomic_json(self.root / "sessions" / (session["session_id"] + ".json"), session)

    def get(self, identifier: str) -> dict:
        session = self.sessions.get(identifier)
        if session is None:
            raise KeyError("Unknown experiment link.")
        if expire(session["current"], time.time()):
            self.save(session)
        return session

    def materials(self, session: dict) -> dict:
        trial = session["current"]
        scene = self.scene_for_trial(trial)
        result = {"trial_id": trial["trial_id"], "scene_id": scene["scene_id"], "targets": descriptors(scene),
                  "tabs": CONDITIONS[trial["condition"]], "images": [],
                  "task_protocol": protocol_for(trial), "reference_object": copy.deepcopy(trial.get("reference_object")),
                  "task_target_ids": trial.get("task_target_ids", [obj["id"] for obj in scene["objects"]])}
        row = self.row_for_trial(trial)
        for target in result["targets"]:
            target["display_label"] = row.get("target_aliases", {}).get(target["id"], target["label"])
            target["is_reference"] = target["id"] == trial.get("reference_object_id")
        if trial["condition"] == "A":
            result["images"] = [{"name": name, "view": i + 1,
                  "url": f"/api/sessions/{session['session_id']}/images/{i}?trial={trial['trial_id']}"}
                  for i, name in enumerate(scene["image_names"])]
        if trial["condition"] == "A":
            if self.image_highlight_path(scene).is_file():
                result["highlight_url"] = (
                    f"/api/sessions/{session['session_id']}/image-highlights?trial={trial['trial_id']}"
                )
        if trial["condition"] == "D":
            config, _ = self.gaussian_asset(scene)
            result["gaussian"] = {**config, "available": True,
                "url": f"/api/sessions/{session['session_id']}/gaussian?trial={trial['trial_id']}"}
        if trial["condition"] == "B":
            display = self.display_for_trial(trial)
            if display and "body" in display:
                if display["source_description_sha256"] != scene["source_hashes"]["description_sha256"]:
                    raise ValueError("Description display annotation does not match its frozen source.")
                if display.get("material_review_sha256") != scene.get("material_review_sha256"):
                    raise ValueError("Reviewed description is stale; regenerate the display material before collection.")
                result["description"] = display["body"]
                result["description_instruction"] = display["instruction"]
                result["description_segments"] = display["segments"]
                if display.get("zh"):
                    result["description_zh"] = copy.deepcopy(display["zh"])
                    result["description_translation_revision"] = display["translation_revision"]
                result["description_orientations"] = [
                    {"object_id": item["object_id"], "text": item["text"]}
                    for item in display.get("orientations", [])
                ]
            else:
                result["description"] = scene["description"]
        if trial["condition"] == "C":
            result["layout"] = {"objects": [{key: copy.deepcopy(obj[key]) for key in ("id", "label", "position_code", "size_code", "heading_code")} for obj in scene["objects"]]}
        return result

    def image_highlight_path(self, scene: dict) -> Path:
        relative = Path("target-highlights") / (scene["scene_id"] + ".json")
        path = self.materials_root / relative
        return path if path.is_file() else self.materials_root / "static" / relative

    def gaussian_asset(self, scene: dict) -> tuple[dict, Path]:
        directory = self.materials_root / "gaussian/assets" / scene["scene_id"]
        config = json.loads((directory / "render.json").read_text())
        asset = directory / "scene.ksplat"
        if asset.stat().st_size != config["bytes"] or config["gaussians"] <= 0:
            raise ValueError("3DGS asset failed integrity validation.")
        return config, asset

    def prepared(self, session: dict, payload: dict) -> dict:
        trial = session["current"]
        if payload.get("trial_id") != trial["trial_id"]:
            raise ValueError("STALE: loaded material belongs to another trial.")
        if trial["condition"] != "D":
            raise ValueError("This readiness acknowledgement is only for the 3DGS viewer.")
        config, _ = self.gaussian_asset(self.scenes[trial["scene_key"]])
        if payload.get("sha256") != config["sha256"]:
            raise ValueError("The rendered 3DGS asset does not match this trial.")
        if not trial.get("material_load"):
            trial["material_load"] = {"ready_at": utc(time.time()), "sha256": config["sha256"],
                                      "gaussians": config["gaussians"], "render_config": copy.deepcopy(config),
                                      "policy": "full download, decode, sort and first render before start"}
            self.save(session)
        return public_trial(session, time.time())

    def rate_block(self, session: dict, payload: dict) -> dict:
        trial = session["current"]
        if session["mode"] != "formal" or trial.get("stage") != "formal" or trial.get("within_block") != 4 or trial["phase"] != "completed":
            raise ValueError("Ratings are collected after the fourth formal scene in each condition.")
        if payload.get("trial_id") != trial["trial_id"]:
            raise ValueError("STALE: rating belongs to another trial.")
        scores = payload.get("ratings", {})
        if not isinstance(scores, dict) or set(scores) != set(RATING_KEYS) or any(type(v) is not int or v not in range(11) for v in scores.values()):
            raise ValueError("Complete four experience ratings from 0 to 10, in integer steps.")
        ease = payload.get("ease")
        if type(ease) is not int or ease not in range(1, 6):
            raise ValueError("Ease of understanding must be from 1 to 5.")
        previous = session.setdefault("block_ratings", {}).get(str(trial["block"]))
        if previous:
            # The participant cannot silently replace a questionnaire with a new schema.
            return public_trial(session, time.time())
        session["block_ratings"][str(trial["block"])] = {
            "condition": trial["condition"], "block": trial["block"], "ratings": scores,
            "schema": RATING_SCHEMA, "scale": {"min": 0, "max": 10, "step": 1}, "ease_scale": [1, 5],
            "instrument": "Four adapted experience items; not a complete NASA-TLX score",
            "ease": ease, "recorded_at": utc(time.time())}
        self.save(session)
        return public_trial(session, time.time())

    def act(self, session: dict, payload: dict) -> dict:
        trial = session["current"]
        if trial["condition"] == "D" and payload.get("type") == "start":
            if not trial.get("material_load"):
                raise ValueError("Wait until the 3DGS scene has fully rendered before starting.")
            config, _ = self.gaussian_asset(self.scenes[trial["scene_key"]])
            if config["sha256"] != trial["material_load"]["sha256"]:
                raise ValueError("The 3DGS asset changed; reload this trial.")
        if change_trial(trial, self.scene_for_trial(trial), payload):
            self.save(session)
        return public_trial(session, time.time())

    def next(self, session: dict, trial_id: str) -> dict:
        if session["current"]["trial_id"] != trial_id:
            return public_trial(session, time.time())
        if session["current"]["phase"] != "completed":
            raise ValueError("Submit the current trial first.")
        if session["index"] + 1 >= len(session["schedule"]):
            raise ValueError("All trials are complete.")
        current = session["current"]
        if session["mode"] == "formal" and current.get("stage") == "formal" and current.get("within_block") == 4:
            if str(current["block"]) not in session.get("block_ratings", {}):
                raise ValueError("Complete the short block questionnaire before continuing.")
        session["index"] += 1
        spec = session["schedule"][session["index"]]
        scenes = self.scenes_for_revision(session.get("material_revision", BASELINE_REVISION))
        session["current"] = new_trial(spec, scenes[spec["scene_key"]], task_protocol=session.get("task_protocol", LEGACY_TASK_PROTOCOL))
        self.save(session)
        return public_trial(session, time.time())

    def preview_condition(self, session: dict, condition: str) -> dict:
        if session["mode"] != "preview":
            raise PermissionError("Formal sessions have a locked condition schedule.")
        if condition not in CONDITIONS:
            raise ValueError("Unknown condition.")
        session["preview_restarts"].append(copy.deepcopy(session["current"]))
        spec = {**session["schedule"][session["index"]], "condition": condition}
        session["material_revision"] = self.material_revision
        session["current"] = new_trial(spec, self.scenes[spec["scene_key"]], task_protocol=session.get("task_protocol", LEGACY_TASK_PROTOCOL))
        self.save(session)
        return public_trial(session, time.time())

    def export(self, session: dict, kind: str) -> tuple[bytes, str]:
        payload = {"format_version": 2, "participant_id": session["participant_id"], "session_id": session["session_id"],
                   "mode": session["mode"], "task_protocol": session.get("task_protocol", LEGACY_TASK_PROTOCOL), "created_at": session["created_at"], "exported_at": utc(time.time()), "trials": session["records"],
                   "study_slot": session.get("study_slot"), "study_version": session.get("study_version"), "feedback": session.get("feedback"), "block_ratings": session.get("block_ratings", {}), "ui_revision": session.get("ui_revision"), "configuration_changes": session.get("configuration_changes", []), "material_revision": session.get("material_revision", BASELINE_REVISION)}
        if kind == "json":
            return json.dumps(payload, ensure_ascii=False, indent=2).encode(), "application/json"
        if kind != "csv":
            raise ValueError("Export format must be JSON or CSV.")
        buffer = io.StringIO()
        fields = ["stage", "block", "scene_set", "scene_code", "within_block", "study_slot", "study_version", "participant_id", "session_id", "mode", "trial_number", "trial_id", "scene_id", "scene_key", "material_set", "condition", "started_at", "ended_at", "timed_out", "elapsed_seconds", "adjustments", "undo", "reset", "reference_switches", "object_id", "label", "placed", "x", "y", "z", "w", "h", "d", "heading_x", "heading_y", "heading_z", "events_json", "time_limit_seconds", "material_revision", "rating_schema", "rating_mental", "rating_physical", "rating_temporal", "rating_performance", "ease_of_understanding", "task_protocol", "reference_object_id", "object_role", "task_target_count", "provided_reference_count", "description_translation_revision"]
        writer = csv.DictWriter(buffer, fieldnames=fields)
        writer.writeheader()
        for trial in session["records"]:
            for obj in trial["objects"]:
                row = {key: trial[key] for key in ["trial_number", "trial_id", "scene_id", "condition", "started_at", "ended_at", "timed_out", "elapsed_seconds"]}
                row.update({key: session[key] for key in ["participant_id", "session_id", "mode"]})
                row.update(scene_key=trial.get("scene_key"), material_set=trial.get("material_set"),
                           study_slot=session.get("study_slot"), study_version=session.get("study_version"))
                row.update({k: trial.get(k) for k in ("stage", "block", "scene_set", "scene_code", "within_block")})
                rating = session.get("block_ratings", {}).get(str(trial.get("block")), {}) if trial.get("stage") == "formal" else {}
                row.update(time_limit_seconds=trial["time_limit_seconds"], material_revision=trial.get("material_revision", BASELINE_REVISION), rating_schema=rating.get("schema", "legacy-six-items-0-100" if rating.get("tlx") else ""))
                row.update({"rating_" + k: rating.get("ratings", {}).get(k) for k in RATING_KEYS})
                row["ease_of_understanding"] = rating.get("ease")
                anchor_id = trial.get("reference_object_id")
                row.update(task_protocol=protocol_for(trial), reference_object_id=anchor_id,
                           object_role="reference" if obj["id"] == anchor_id else "target",
                           task_target_count=len(trial["objects"]) - int(anchor_id is not None),
                           provided_reference_count=int(anchor_id is not None),
                           description_translation_revision=trial.get("description_display", {}).get("translation_revision"))
                row.update(trial["counts"])
                row.update(object_id=obj["id"], label=obj["label"], placed=obj["position_code"] is not None,
                           events_json=json.dumps(trial["events"], ensure_ascii=False, separators=(",", ":")))
                row.update(obj["position_code"] or {})
                row.update(obj["size_code"])
                row.update({"heading_" + key: val for key, val in (obj["heading_code"] or {}).items()})
                # Keep spreadsheet imports from interpreting user-supplied text as formulas.
                writer.writerow({key: ("'" + val if isinstance(val, str) and val.startswith(("=", "+", "-", "@")) else val) for key, val in row.items()})
        return buffer.getvalue().encode("utf-8-sig"), "text/csv; charset=utf-8"


class Handler(BaseHTTPRequestHandler):
    server_version = "SceneStudy/1.0"

    @property
    def store(self) -> Store:
        return self.server.store

    def reply(self, data: bytes, content_type: str, status: int = 200, extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def json(self, value: dict, status: int = 200) -> None:
        self.reply(json.dumps(value, ensure_ascii=False).encode(), "application/json; charset=utf-8", status)

    def body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length < 55 * 1024 * 1024:
            raise ValueError("Invalid or oversized request.")
        result = json.loads(self.rfile.read(length))
        if not isinstance(result, dict):
            raise ValueError("Request body must be a JSON object.")
        return result

    def admin(self) -> None:
        token = self.headers.get("Authorization", "").removeprefix("Bearer ")
        if not secrets.compare_digest(token, self.store.admin_token):
            raise PermissionError("Researcher access key required.")

    def do_GET(self) -> None:
        self.dispatch(False)

    def do_POST(self) -> None:
        self.dispatch(True)

    def dispatch(self, post: bool) -> None:
        try:
            parsed = urlparse(self.path)
            parts = parsed.path.strip("/").split("/")
            query = parse_qs(parsed.query)
            # Authorize under the store lock, then stream outside it: a large
            # download must never block another participant's save or timeout.
            if not post and len(parts) == 4 and parts[:2] == ["api", "sessions"] and parts[3] == "gaussian":
                with self.store.lock:
                    session = self.store.get(parts[2])
                    trial = session["current"]
                    if query.get("trial", [None])[0] != trial["trial_id"]:
                        raise KeyError("3DGS asset belongs to a different trial.")
                    if trial["condition"] != "D":
                        raise PermissionError("3DGS is unavailable in this reference condition.")
                    _, asset = self.store.gaussian_asset(self.store.scene_for_trial(trial))
                self.stream_asset(asset)
                return
            with self.store.lock:
                if parts[:2] == ["api", "admin"]:
                    self.admin()
                    action = "/".join(parts[2:])
                    if action == "catalog" and not post:
                        self.json(self.store.catalog())
                    elif action == "slot-settings" and post:
                        self.json(self.store.set_slot_limits(self.body()))
                    elif action == "feedback" and post:
                        self.json(self.store.feedback(self.body()))
                    elif action == "delete-session" and post:
                        self.json(self.store.delete_session(self.body()))
                    elif action == "delete-feedback" and post:
                        self.json(self.store.delete_feedback(self.body()))
                    elif action == "sessions" and post:
                        session = self.store.create(self.body())
                        self.json({"session_id": session["session_id"], "participant_id": session["participant_id"], "url": "/?session=" + session["session_id"]})
                    elif action == "export" and not post:
                        session = self.store.get(query.get("session", [""])[0])
                        self.export_response(session, query)
                    else:
                        raise KeyError("Unknown researcher route.")
                    return
                if parts[:2] == ["api", "sessions"] and len(parts) >= 3:
                    session = self.store.get(parts[2])
                    action = "/".join(parts[3:])
                    if not post and not action:
                        self.json(public_trial(session, time.time()))
                    elif not post and action == "materials":
                        self.json(self.store.materials(session))
                    elif not post and action.startswith("images/"):
                        trial = session["current"]
                        if query.get("trial", [None])[0] != trial["trial_id"]:
                            raise KeyError("Image belongs to a different trial.")
                        if trial["condition"] != "A":
                            raise PermissionError("Images are unavailable in this reference condition.")
                        index = int(parts[-1])
                        scene = self.store.scenes[trial["scene_key"]]
                        if index not in range(len(scene["image_names"])):
                            raise KeyError("Unknown view.")
                        self.reply((self.store.root / "scenes" / scene["key"] / f"image_{index}.bin").read_bytes(), scene["image_media_types"][index])
                    elif not post and action == "image-highlights":
                        trial = session["current"]
                        if query.get("trial", [None])[0] != trial["trial_id"]:
                            raise KeyError("Image highlights belong to a different trial.")
                        if trial["condition"] != "A":
                            raise PermissionError("Image highlights are available in the Images condition.")
                        scene = self.store.scene_for_trial(trial)
                        data = self.store.image_highlight_path(scene)
                        self.reply(data.read_bytes(), "application/json")
                    elif post and action == "prepared":
                        self.json(self.store.prepared(session, self.body()))
                    elif post and action == "ratings":
                        self.json(self.store.rate_block(session, self.body()))
                    elif post and action == "feedback":
                        self.store.feedback({**self.body(), "session_id": session["session_id"]}, participant=True)
                        self.json(public_trial(session, time.time()))
                    elif post and action == "events":
                        self.json(self.store.act(session, self.body()))
                    elif post and action == "next":
                        self.json(self.store.next(session, self.body().get("trial_id")))
                    elif post and action == "condition":
                        self.json(self.store.preview_condition(session, self.body().get("condition")))
                    elif not post and action == "export":
                        self.export_response(session, query)
                    else:
                        raise KeyError("Unknown participant route.")
                    return
            if post:
                raise KeyError("Unknown route.")
            if parsed.path in {"/", "/index.html", "/researcher", "/feedback"}:
                page = {"/researcher": "researcher.html", "/feedback": "feedback.html"}.get(parsed.path, "index.html")
                path = STATIC / page
            elif parsed.path.startswith("/vendor/"):
                name = parsed.path.removeprefix("/vendor/")
                if name not in {"three.module.min.js", "three.core.min.js", "OrbitControls.js", "THREE_LICENSE.txt",
                                "gaussian-splats-3d.module.js", "GAUSSIAN_SPLATS_3D_LICENSE.txt"}:
                    raise KeyError("Unknown library.")
                path = THREE / name
            else:
                path = (STATIC / parsed.path.lstrip("/")).resolve()
                if STATIC not in path.parents:
                    raise KeyError("Unknown asset.")
            if not path.is_file():
                raise KeyError("Not found.")
            content_type = "text/javascript" if path.suffix in {".js", ".mjs"} else mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            self.reply(path.read_bytes(), content_type)
        except PermissionError as error:
            self.json({"error": str(error)}, 403)
        except KeyError as error:
            self.json({"error": str(error)}, 404)
        except (ValueError, TypeError, IndexError) as error:
            self.json({"error": str(error)}, 409 if "STALE:" in str(error) else 400)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as error:
            import traceback
            traceback.print_exc()
            self.json({"error": "Server error: " + str(error)}, 500)

    def stream_asset(self, path: Path) -> None:
        size = path.stat().st_size
        start, end, status = 0, size - 1, 200
        requested = self.headers.get("Range")
        if requested:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested)
            if not match or not any(match.groups()):
                self.reply(b"", "application/octet-stream", 416,
                           {"Content-Range": f"bytes */{size}"})
                return
            first, last = match.groups()
            if first:
                start = int(first)
                end = min(int(last), size - 1) if last else size - 1
            else:
                start = max(0, size - int(last))
            if start > end or start >= size:
                self.reply(b"", "application/octet-stream", 416,
                           {"Content-Range": f"bytes */{size}"})
                return
            status = 206
        self.send_response(status)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "private, no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with path.open("rb") as source:
            source.seek(start)
            remaining = end - start + 1
            while remaining:
                chunk = source.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def export_response(self, session: dict, query: dict) -> None:
        kind = query.get("format", ["json"])[0]
        content, media_type = self.store.export(session, kind)
        self.reply(content, media_type, extra={"Content-Disposition": f'attachment; filename="{session["participant_id"]}.{kind}"'})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--data-dir", type=Path, required=True, help="Scene snapshots and private session state")
    parser.add_argument("--materials-root", type=Path, help="Study plan and aligned browser assets (defaults to data directory)")
    args = parser.parse_args()
    store = Store(args.data_dir, materials_root=args.materials_root)
    if store.study_plan:
        from .study import validate_materials

        validate_materials(store)
        print("Formal collection is enabled." if store.study_plan["ready_for_formal_collection"]
              else "The study plan is ready for preview.", flush=True)
    # Reconcile deadlines after restarts and even while a browser is closed.
    def deadlines() -> None:
        while True:
            with store.lock:
                for session in store.sessions.values():
                    if expire(session["current"], time.time()):
                        store.save(session)
            time.sleep(0.5)
    threading.Thread(target=deadlines, daemon=True).start()
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        server.store = store
        port = server.server_port
        print(f"Researcher: http://127.0.0.1:{port}/researcher#key={store.admin_token}", flush=True)
        print(f"Listening: http://{args.host}:{port}; records: {store.root / 'sessions'}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
