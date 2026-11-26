from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from egolayout.benchmark.manifest import load_manifest
from egolayout.benchmark.queries import normalize_label
from .progress import SceneProgress
from .schema import parse_and_validate_with_metadata


REPORT_VERSION = 7
PAPER_METRICS = {
    "match_rate": ("evaluation", "match_rate"),
    "visibility": ("object_visibility", "mean_view_iou"),
    "cross_view_id": ("cross_view_identity", "exact_accuracy"),
    "position": ("position", "axis_accuracy"),
    "size": ("size", "axis_accuracy"),
    "heading": ("heading", "within_45_degrees"),
}


def score_run(
    manifest_path: Path | str,
    run_dir: Path | str,
    ground_truth_dir: Path | str,
    sources: set[str] | None = None,
    limit: int | None = None,
    metrics_output_path: Path | str | None = None,
) -> dict[str, Any]:
    manifest = load_manifest(manifest_path)
    run_dir = Path(run_dir)
    ground_truth_dir = Path(ground_truth_dir)
    selected = [
        scene for scene in manifest["scenes"] if not sources or scene["source"] in sources
    ]
    if limit is not None:
        selected = selected[:limit]

    reports: list[dict[str, Any]] = []
    progress = SceneProgress("score", len(selected), details={"scored": 0, "unavailable": 0})
    counts = {"scored": 0, "unavailable": 0}
    for scene in selected:
        gt_path = ground_truth_dir / scene["source"] / f"{scene['scene_id']}.json"
        response_path = run_dir / "responses" / scene["source"] / f"{scene['scene_id']}.json"
        gt = _load_json(gt_path)
        if gt is None:
            report = _unavailable_scene(scene, "missing_ground_truth")
        else:
            report = score_scene(gt, _load_json(response_path))
        reports.append(report)
        if report["evaluation_status"] == "evaluable":
            counts["scored"] += 1
            status = "scored"
        else:
            counts["unavailable"] += 1
            status = "unavailable"
        progress.update(scene_id=scene["scene_id"], status=status, details=counts)
    progress.finish(details=counts)

    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for report in reports:
        by_source[report["source"]].append(report)
    aggregate = {
        source: _aggregate(source_reports, source)
        for source, source_reports in sorted(by_source.items())
    }
    aggregate["all"] = _aggregate(reports, "all")
    paper_scores = {source: {metric: result[section][field] for metric, (section, field) in PAPER_METRICS.items()}
                    for source, result in aggregate.items() if source != "all"}
    counts_by_source = {source: len(items) for source, items in by_source.items()}
    weights = {source: count / len(reports) for source, count in counts_by_source.items()}
    paper_scores["overall"] = {
        metric: (
            sum(weights[source] * paper_scores[source][metric] for source in weights)
            if weights and all(paper_scores[source][metric] is not None for source in weights)
            else None
        )
        for metric in PAPER_METRICS
    }
    result = {
        "version": REPORT_VERSION,
        "manifest": str(Path(manifest_path).resolve()),
        "run_dir": str(run_dir.resolve()),
        "ground_truth_dir": str(ground_truth_dir.resolve()),
        "selection": {
            "sources": sorted(sources) if sources else None,
            "limit": limit,
            "selected_scenes": len(selected),
            "manifest_scenes": len(manifest["scenes"]),
        },
        "metric_policy": {
            "task": "fixed_gt_sampled_targets",
            "matching": (
                "exact normalized query label, then minimum joint visibility/position/size cost "
                "within the fixed same-label candidate set"
            ),
            "missing_target": (
                "zero credit for visibility, position and size. Excluded from cross-view "
                "identity and heading accuracy. Assigned 180-degree heading deviation when eligible."
            ),
            "cross_view_identity": (
                "exact visible-view set equality among matched targets visible in at least "
                "two ground-truth views"
            ),
            "heading_accuracy": (
                "horizontal angular error at most 45 degrees among matched targets with "
                "eligible ground-truth headings and valid predicted headings"
            ),
            "extra_prediction": "ignored and never receives credit",
            "aggregation": "micro within each source, then weighted by the number of scenes",
        },
        "aggregate": aggregate,
        "paper_scores": paper_scores,
        "paper_source_weights": weights,
        "scenes": reports,
    }
    output = Path(metrics_output_path) if metrics_output_path else run_dir / "metrics.json"
    _atomic_json(output, result)
    return result


def score_scene(gt: dict[str, Any], response: dict[str, Any] | None) -> dict[str, Any]:
    acc = _new_accumulator()
    acc["scenes"] = 1
    gt_objects = _valid_objects(gt.get("target", {}).get("objects", []))
    query_objects = gt.get("evaluation_query", {}).get("objects")
    if (
        gt.get("evaluation_status") != "evaluable"
        or not gt_objects
        or not isinstance(query_objects, list)
        or not query_objects
    ):
        acc["unavailable_scenes"] = 1
        return _scene_report(gt, acc, "gt_unavailable_or_legacy_schema", {}, [])

    acc["evaluable_scenes"] = 1
    prediction, errors, parsing = _prediction_from_response(response, int(gt.get("num_views", 3)))
    pred_objects = _valid_objects(prediction.get("objects", [])) if prediction else []
    all_objects = _valid_objects(gt.get("all_target", {}).get("objects", []))
    all_objects_by_id = {str(item.get("id")): item for item in all_objects}
    query_by_id = {
        str(item.get("id")): item
        for item in query_objects
        if isinstance(item, dict) and item.get("id")
    }
    predictions_by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in pred_objects:
        predictions_by_label[normalize_label(item["label"])].append(item)

    acc["queried_objects"] = len(gt_objects)
    for target in gt_objects:
        label = normalize_label(target["label"])
        candidates = predictions_by_label.get(label, [])
        prediction_item = candidates.pop(0) if candidates else None
        if prediction_item is not None:
            acc["matched_objects"] += 1
        query = query_by_id.get(str(target.get("id")), {})
        candidate_targets = [
            all_objects_by_id[candidate_id]
            for candidate_id in query.get("candidate_all_target_ids", [])
            if candidate_id in all_objects_by_id
        ]
        if not candidate_targets:
            candidate_targets = [target]
        matched_target = (
            min(
                candidate_targets,
                key=lambda item: _approximate_instance_cost(item, prediction_item),
            )
            if prediction_item is not None
            else target
        )
        _score_target(matched_target, prediction_item, acc)

    return _scene_report(
        gt,
        acc,
        None if response is not None else "missing_response",
        parsing,
        errors,
    )


def _score_target(
    target: dict[str, Any], prediction: dict[str, Any] | None, acc: dict[str, float]
) -> None:
    gt_views = set(target["observed_in"])
    pred_views = set(prediction["observed_in"]) if prediction is not None else set()
    union = gt_views | pred_views
    acc["visibility_iou_sum"] += len(gt_views & pred_views) / len(union) if union else 1.0
    acc["visibility_support"] += 1

    if prediction is not None and len(gt_views) > 1:
        acc["cross_view_support"] += 1
        acc["cross_view_exact"] += int(gt_views == pred_views)

    for axis in ("x", "y", "z"):
        acc["position_support"] += 1
        acc["position_correct"] += int(
            prediction is not None
            and prediction["position_code"][axis] == target["position_code"][axis]
        )

    for axis in ("w", "h", "d"):
        acc["size_support"] += 1
        acc["size_correct"] += int(
            prediction is not None
            and prediction["size_code"][axis] == target["size_code"][axis]
        )

    gt_heading = target.get("heading_code")
    if isinstance(gt_heading, dict):
        acc["heading_gt_support"] += 1
        pred_heading = prediction.get("heading_code") if prediction is not None else None
        angle = _heading_angle(gt_heading, pred_heading) if isinstance(pred_heading, dict) else None
        if angle is None:
            acc["heading_angular_error_sum"] += 180.0
        else:
            acc["heading_support"] += 1
            acc["heading_angular_error_sum"] += angle
            acc["heading_within45"] += int(angle <= 45.0 + 1e-6)


def _approximate_instance_cost(
    target: dict[str, Any], prediction: dict[str, Any]
) -> float:
    gt_views = set(target["observed_in"])
    pred_views = set(prediction["observed_in"])
    union = gt_views | pred_views
    visibility_cost = 1.0 - (len(gt_views & pred_views) / len(union) if union else 1.0)
    position_cost = sum(
        abs(target["position_code"][axis] - prediction["position_code"][axis])
        for axis in ("x", "y", "z")
    ) / 12.0
    size_differences = []
    for axis in ("w", "h", "d"):
        left = target["size_code"][axis]
        right = prediction["size_code"][axis]
        size_differences.append(abs(left - right) / 2.0 if type(right) is int else 1.0)
    size_cost = sum(size_differences) / 3.0
    return 0.45 * visibility_cost + 0.35 * position_cost + 0.20 * size_cost


def _derive(acc: dict[str, float]) -> dict[str, Any]:
    mean_heading_deviation = _ratio_or_none(
        acc["heading_angular_error_sum"], acc["heading_gt_support"]
    )
    heading = {
        "mean_angular_deviation_degrees": mean_heading_deviation,
        "normalized_angular_deviation": (
            mean_heading_deviation / 180.0 if mean_heading_deviation is not None else None
        ),
        "within_45_degrees": _ratio_or_none(
            acc["heading_within45"], acc["heading_support"]
        ),
        "support": int(acc["heading_support"]),
        "eligible_gt_support": int(acc["heading_gt_support"]),
    }
    return {
        "evaluation": {
            "scene_count": int(acc["scenes"]),
            "evaluable_scene_count": int(acc["evaluable_scenes"]),
            "unavailable_scene_count": int(acc["unavailable_scenes"]),
            "queried_object_count": int(acc["queried_objects"]),
            "matched_output_count": int(acc["matched_objects"]),
            "match_rate": _ratio_or_none(acc["matched_objects"], acc["queried_objects"]),
        },
        "object_visibility": {
            "mean_view_iou": _ratio_or_none(acc["visibility_iou_sum"], acc["visibility_support"]),
            "support": int(acc["visibility_support"]),
        },
        "cross_view_identity": {
            "exact_accuracy": _ratio_or_none(acc["cross_view_exact"], acc["cross_view_support"]),
            "support": int(acc["cross_view_support"]),
        },
        "position": {
            "axis_accuracy": _ratio_or_none(acc["position_correct"], acc["position_support"]),
            "support": int(acc["position_support"]),
        },
        "size": {
            "axis_accuracy": _ratio_or_none(acc["size_correct"], acc["size_support"]),
            "support": int(acc["size_support"]),
        },
        "heading": heading,
    }


def _aggregate(reports: list[dict[str, Any]], source: str) -> dict[str, Any]:
    acc = _new_accumulator()
    for report in reports:
        for key, value in report.get("_accumulators", {}).items():
            acc[key] += value
    result = _derive(acc)
    result["source"] = source
    return result


def _scene_report(
    gt: dict[str, Any],
    acc: dict[str, float],
    error: str | None,
    parsing: dict[str, Any],
    parsing_errors: list[str],
) -> dict[str, Any]:
    return {
        "scene_id": gt.get("scene_id", "unknown"),
        "source": gt.get("source", "unknown"),
        "evaluation_status": "evaluable" if acc["evaluable_scenes"] else "gt_unavailable",
        "error": error,
        "query": gt.get("evaluation_query", {}),
        "response_parsing": {
            "extraction": parsing.get("extraction"),
            "normalization_actions": parsing.get("normalization_actions", []),
            "errors": parsing_errors,
        },
        "metrics": _derive(acc),
        "_accumulators": acc,
    }


def _unavailable_scene(scene: dict[str, Any], error: str) -> dict[str, Any]:
    acc = _new_accumulator()
    acc["scenes"] = 1
    acc["unavailable_scenes"] = 1
    return {
        "scene_id": scene["scene_id"],
        "source": scene["source"],
        "evaluation_status": "gt_unavailable",
        "error": error,
        "query": {},
        "response_parsing": {},
        "metrics": _derive(acc),
        "_accumulators": acc,
    }


def _prediction_from_response(
    response: dict[str, Any] | None, num_views: int
) -> tuple[dict[str, Any] | None, list[str], dict[str, Any]]:
    if not isinstance(response, dict):
        return None, ["missing_response"], {}
    raw = response.get("raw_content")
    if isinstance(raw, str):
        return parse_and_validate_with_metadata(raw, num_views)
    parsed = response.get("parsed_output")
    if parsed is None:
        return None, list(response.get("validation_errors", [])), {}
    return parse_and_validate_with_metadata(json.dumps(parsed), num_views)


def _valid_objects(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    valid: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict) or not isinstance(item.get("label"), str):
            continue
        if not isinstance(item.get("observed_in"), list):
            continue
        if not isinstance(item.get("position_code"), dict):
            continue
        if not isinstance(item.get("size_code"), dict):
            continue
        valid.append(item)
    return valid


def _heading_angle(left: dict[str, Any], right: dict[str, Any]) -> float | None:
    first = np.asarray([left.get("x", 0), left.get("z", 0)], dtype=np.float64)
    second = np.asarray([right.get("x", 0), right.get("z", 0)], dtype=np.float64)
    first_norm = float(np.linalg.norm(first))
    second_norm = float(np.linalg.norm(second))
    if not all(math.isfinite(norm) and norm >= 1e-8 for norm in (first_norm, second_norm)):
        return None
    cosine = float(np.clip(np.dot(first, second) / (first_norm * second_norm), -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def _new_accumulator() -> dict[str, float]:
    return {
        key: 0.0
        for key in (
            "scenes",
            "evaluable_scenes",
            "unavailable_scenes",
            "queried_objects",
            "matched_objects",
            "visibility_iou_sum",
            "visibility_support",
            "cross_view_exact",
            "cross_view_support",
            "position_correct",
            "position_support",
            "size_correct",
            "size_support",
            "heading_angular_error_sum",
            "heading_within45",
            "heading_support",
            "heading_gt_support",
        )
    }


def _ratio_or_none(numerator: float, denominator: float) -> float | None:
    return float(numerator / denominator) if denominator else None


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_strip_internal(value), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _strip_internal(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _strip_internal(item)
            for key, item in value.items()
            if not key.startswith("_")
        }
    if isinstance(value, list):
        return [_strip_internal(item) for item in value]
    return value
