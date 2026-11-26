from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path
from typing import Any


OBJECT_FIELDS = {
    "id",
    "label",
    "observed_in",
    "position_code",
    "size_code",
    "heading_code",
}
POSITION_VALUES = {-2, -1, 0, 1, 2}
SIZE_VALUES = {1, 2, 3, None}
HEADING_VALUES = {
    (-1, 0, -1),
    (0, 0, -1),
    (1, 0, -1),
    (-1, 0, 0),
    (1, 0, 0),
    (-1, 0, 1),
    (0, 0, 1),
    (1, 0, 1),
}
LABEL_RE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")
FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)
KNOWN_JSON_KEYS = (
    "objects", "id", "label", "observed_in", "position_code", "size_code",
    "heading_code", "x", "y", "z", "w", "h", "d",
)
KNOWN_KEY_RE = re.compile(
    r"([,{]\s*)(" + "|".join(KNOWN_JSON_KEYS) + r")\s*:",
    re.IGNORECASE,
)
OBJECT_FIELD_ALIASES = {
    "name": "label",
    "visible_in": "observed_in",
    "observed_views": "observed_in",
    "views": "observed_in",
    "position": "position_code",
    "size": "size_code",
    "heading": "heading_code",
    "orientation": "heading_code",
}


def load_prompts(path: Path | str) -> tuple[str, str]:
    """Extract the System Prompt and User Prompt fenced blocks."""
    text = Path(path).read_text(encoding="utf-8")
    sections: dict[str, str] = {}
    for heading, body in re.findall(
        r"^##\s+(System Prompt|User Prompt)\s*$\s*```text\s*\n(.*?)\n```",
        text,
        flags=re.MULTILINE | re.DOTALL,
    ):
        sections[heading] = body.strip()
    missing = {"System Prompt", "User Prompt"} - sections.keys()
    if missing:
        raise ValueError(f"Missing prompt sections in {path}: {sorted(missing)}")
    return sections["System Prompt"], sections["User Prompt"]


def parse_and_validate(raw_text: str, num_views: int) -> tuple[Any | None, list[str]]:
    value, errors, _ = parse_and_validate_with_metadata(raw_text, num_views)
    return value, errors


def parse_and_validate_with_metadata(
    raw_text: str, num_views: int
) -> tuple[Any | None, list[str], dict[str, Any]]:
    """Parse and canonically normalize a model answer while retaining an audit trail."""
    parsed, extraction, raw_json_valid, parse_error = _extract_json(raw_text)
    metadata: dict[str, Any] = {
        "raw_json_valid": raw_json_valid,
        "extraction": extraction,
        "strict_validation_errors": [],
        "normalization_actions": [],
    }
    if parse_error is not None:
        return None, [f"invalid_json: {parse_error}"], metadata

    metadata["strict_validation_errors"] = validate_prediction(parsed, num_views)
    normalized, actions, normalization_errors = normalize_prediction(parsed, num_views)
    metadata["normalization_actions"] = actions
    if normalized is None:
        return None, normalization_errors, metadata
    errors = [*normalization_errors, *validate_prediction(normalized, num_views)]
    return normalized, errors, metadata


def normalize_prediction(
    value: Any, num_views: int
) -> tuple[dict[str, Any] | None, list[str], list[str]]:
    actions: list[str] = []
    errors: list[str] = []
    if isinstance(value, list):
        value = {"objects": value}
        actions.append("top_level: wrapped_object_array")
    if not isinstance(value, dict):
        return None, actions, ["top_level_not_object"]
    objects = value.get("objects")
    if not isinstance(objects, list):
        return None, actions, ["objects_not_array"]
    extra_top = sorted(set(value) - {"objects"})
    if extra_top:
        actions.append(f"top_level: ignored_fields={extra_top}")

    normalized_objects: list[dict[str, Any]] = []
    for source_index, item in enumerate(objects):
        prefix = f"objects[{source_index}]"
        normalized = _normalize_object(item, source_index, num_views, actions)
        if normalized is None:
            actions.append(f"{prefix}: dropped_unrecoverable_object")
            continue
        normalized["id"] = f"o{len(normalized_objects) + 1}"
        if not isinstance(item, dict) or item.get("id") != normalized["id"]:
            actions.append(f"{prefix}.id: assigned_{normalized['id']}")
        normalized_objects.append(normalized)
    return {"objects": normalized_objects}, actions, errors


def validate_prediction(value: Any, num_views: int) -> list[str]:
    errors: list[str] = []
    if not isinstance(value, dict):
        return ["top_level_not_object"]
    if set(value) != {"objects"}:
        errors.append(f"top_level_fields: expected ['objects'], got {sorted(value)}")
    objects = value.get("objects")
    if not isinstance(objects, list):
        errors.append("objects_not_array")
        return errors

    expected_ids = [f"o{i}" for i in range(1, len(objects) + 1)]
    actual_ids: list[Any] = []
    for index, obj in enumerate(objects):
        prefix = f"objects[{index}]"
        if not isinstance(obj, dict):
            errors.append(f"{prefix}: not_object")
            continue
        if set(obj) != OBJECT_FIELDS:
            errors.append(
                f"{prefix}: fields expected {sorted(OBJECT_FIELDS)}, got {sorted(obj)}"
            )
        actual_ids.append(obj.get("id"))
        label = obj.get("label")
        if not isinstance(label, str) or LABEL_RE.fullmatch(label) is None:
            errors.append(f"{prefix}.label: not_lowercase_snake_case")

        observed = obj.get("observed_in")
        if (
            not isinstance(observed, list)
            or not observed
            or any(type(v) is not int or v < 1 or v > num_views for v in observed)
            or observed != sorted(set(observed))
        ):
            errors.append(f"{prefix}.observed_in: invalid_for_{num_views}_views")

        _validate_axis_dict(
            obj.get("position_code"),
            ("x", "y", "z"),
            POSITION_VALUES,
            f"{prefix}.position_code",
            errors,
        )
        _validate_axis_dict(
            obj.get("size_code"),
            ("w", "h", "d"),
            SIZE_VALUES,
            f"{prefix}.size_code",
            errors,
        )
        heading = obj.get("heading_code")
        if heading is not None:
            if not isinstance(heading, dict) or set(heading) != {"x", "y", "z"}:
                errors.append(f"{prefix}.heading_code: invalid_fields")
            else:
                vector = (heading.get("x"), heading.get("y"), heading.get("z"))
                if vector not in HEADING_VALUES:
                    errors.append(f"{prefix}.heading_code: invalid_vector")

    if actual_ids != expected_ids:
        errors.append(f"object_ids_not_consecutive: expected {expected_ids}, got {actual_ids}")
    return errors


def _extract_json(raw_text: Any) -> tuple[Any | None, str | None, bool, str | None]:
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None, None, False, "empty response"
    stripped = raw_text.strip()
    try:
        return json.loads(stripped), "direct", True, None
    except json.JSONDecodeError as direct_error:
        last_error: Exception = direct_error

    fenced_candidates = [item.strip() for item in FENCED_JSON_RE.findall(stripped)]
    for candidate in reversed(fenced_candidates):
        try:
            return json.loads(candidate), "markdown_fence", False, None
        except json.JSONDecodeError as exc:
            last_error = exc

    repair_inputs = [*reversed(fenced_candidates), stripped]
    for candidate_text in repair_inputs:
        repaired = _repair_common_json(candidate_text)
        if repaired == candidate_text:
            continue
        try:
            return json.loads(repaired), "repaired_json", False, None
        except json.JSONDecodeError as exc:
            last_error = exc
        candidate, repair_error = _extract_embedded_candidate(repaired)
        if candidate is not None:
            return candidate, "repaired_json", False, None
        if repair_error is not None:
            last_error = repair_error

    for candidate_text in repair_inputs:
        candidate = _extract_python_literal(candidate_text)
        if candidate is not None:
            return candidate, "python_literal", False, None

    candidate, embedded_error = _extract_embedded_candidate(stripped)
    if candidate is not None:
        return candidate, "embedded_json", False, None
    if embedded_error is not None:
        last_error = embedded_error

    for candidate_text in repair_inputs:
        partial = _recover_complete_objects(_repair_common_json(candidate_text))
        if partial is not None:
            return partial, "partial_objects", False, None
    return None, None, False, str(last_error)


def _repair_common_json(text: str) -> str:
    """Repair syntax only; never invent a field or semantic value."""
    repaired = text.translate(str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"}))
    repaired = KNOWN_KEY_RE.sub(lambda match: f'{match.group(1)}"{match.group(2)}":', repaired)
    repaired = _repair_fixed_string_fields(repaired)
    return re.sub(r",\s*([}\]])", r"\1", repaired)


def _extract_python_literal(text: str) -> Any | None:
    try:
        candidate = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        return None
    if isinstance(candidate, dict) and isinstance(candidate.get("objects"), list):
        return candidate
    if isinstance(candidate, list) and all(isinstance(item, dict) for item in candidate):
        return candidate
    return None


def _recover_complete_objects(text: str) -> dict[str, list[dict[str, Any]]] | None:
    """Keep complete generated objects from a truncated array; omit the partial tail."""
    match = re.search(r'"objects"\s*:\s*\[', text)
    if match is None:
        return None
    decoder = json.JSONDecoder()
    position = match.end()
    objects: list[dict[str, Any]] = []
    while position < len(text):
        while position < len(text) and (text[position].isspace() or text[position] == ","):
            position += 1
        if position >= len(text) or text[position] == "]":
            break
        try:
            candidate, consumed = decoder.raw_decode(text[position:])
        except json.JSONDecodeError:
            break
        if not isinstance(candidate, dict):
            break
        objects.append(candidate)
        position += consumed
    return {"objects": objects} if objects else None


def _repair_fixed_string_fields(text: str) -> str:
    """Repair missing quotes only for the schema's constrained id/label values."""
    repaired = re.sub(
        r'("(?:id|label)"\s*:\s*")([A-Za-z][A-Za-z0-9_]*)(\s*,)',
        r'\1\2"\3',
        text,
    )
    return re.sub(
        r'("(?:id|label)"\s*:\s*)(?!")([A-Za-z][A-Za-z0-9_]*)(\s*,)',
        r'\1"\2"\3',
        repaired,
    )


def _extract_embedded_candidate(
    text: str,
) -> tuple[Any | None, json.JSONDecodeError | None]:
    decoder = json.JSONDecoder()
    object_candidates: list[dict[str, Any]] = []
    array_candidates: list[list[Any]] = []
    last_error: json.JSONDecodeError | None = None
    for index, character in enumerate(text):
        if character not in "[{":
            continue
        try:
            candidate, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError as exc:
            last_error = exc
            continue
        if isinstance(candidate, dict) and isinstance(candidate.get("objects"), list):
            object_candidates.append(candidate)
        elif isinstance(candidate, list) and all(
            isinstance(item, dict) for item in candidate
        ):
            array_candidates.append(candidate)
    if object_candidates:
        return object_candidates[-1], None
    if array_candidates:
        return array_candidates[-1], None
    return None, last_error


def _canonicalize_object_fields(
    item: dict[str, Any], prefix: str, actions: list[str]
) -> dict[str, Any]:
    normalized = dict(item)
    for alias, canonical in OBJECT_FIELD_ALIASES.items():
        if canonical not in normalized and alias in normalized:
            normalized[canonical] = normalized[alias]
            actions.append(f"{prefix}.{alias}: renamed_to_{canonical}")
    return normalized

def _normalize_object(
    item: Any,
    source_index: int,
    num_views: int,
    actions: list[str],
) -> dict[str, Any] | None:
    prefix = f"objects[{source_index}]"
    if not isinstance(item, dict):
        return None
    item = _canonicalize_object_fields(item, prefix, actions)
    label = item.get("label")
    if not isinstance(label, str) or not label.strip():
        return None
    normalized_label = _normalize_label(label)
    if normalized_label != label:
        actions.append(f"{prefix}.label: normalized_to_{normalized_label}")

    observed = item.get("observed_in")
    if isinstance(observed, str):
        parsed_views = re.findall(r"\d+(?:\.\d+)?", observed)
        if parsed_views:
            observed = parsed_views
            actions.append(f"{prefix}.observed_in: parsed_string_list")
    if not isinstance(observed, (list, tuple, set)):
        observed = [observed]
        actions.append(f"{prefix}.observed_in: wrapped_scalar")
    normalized_views: list[int] = []
    for value in observed:
        number = _coerce_number(value)
        if number is None:
            continue
        view = min(max(int(round(number)), 1), num_views)
        normalized_views.append(view)
        if type(value) is not int or value != view:
            actions.append(f"{prefix}.observed_in: coerced_{value}_to_{view}")
    normalized_views = sorted(set(normalized_views))
    if not normalized_views:
        return None

    position = _normalize_axis_value(
        item.get("position_code"),
        ("x", "y", "z"),
        -2,
        2,
        False,
        f"{prefix}.position_code",
        actions,
    )
    size = _normalize_axis_value(
        item.get("size_code"),
        ("w", "h", "d"),
        1,
        3,
        True,
        f"{prefix}.size_code",
        actions,
    )
    if position is None or size is None:
        return None
    heading = _normalize_heading(item.get("heading_code"), f"{prefix}.heading_code", actions)

    extra = sorted(set(item) - OBJECT_FIELDS)
    if extra:
        actions.append(f"{prefix}: ignored_fields={extra}")
    return {
        "id": item.get("id"),
        "label": normalized_label,
        "observed_in": normalized_views,
        "position_code": position,
        "size_code": size,
        "heading_code": heading,
    }


def _parse_structured_value(value: Any) -> Any | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(text)
        except (json.JSONDecodeError, SyntaxError, ValueError):
            continue
        if isinstance(parsed, (dict, list, tuple)):
            return parsed
    return None

def _normalize_axis_value(
    value: Any,
    axes: tuple[str, str, str],
    minimum: int,
    maximum: int,
    allow_none: bool,
    name: str,
    actions: list[str],
) -> dict[str, int | None] | None:
    parsed_string = _parse_structured_value(value)
    if parsed_string is not None:
        value = parsed_string
        actions.append(f"{name}: parsed_string_value")
    if isinstance(value, (list, tuple)) and len(value) == len(axes):
        value = dict(zip(axes, value))
        actions.append(f"{name}: converted_array_to_object")
    if not isinstance(value, dict) or any(axis not in value for axis in axes):
        return None
    result: dict[str, int | None] = {}
    for axis in axes:
        original = value.get(axis)
        if original is None and allow_none:
            result[axis] = None
            continue
        number = _coerce_number(original)
        if number is None:
            if allow_none:
                result[axis] = None
                actions.append(f"{name}.{axis}: invalid_value_replaced_with_null")
                continue
            return None
        normalized = min(max(int(round(number)), minimum), maximum)
        result[axis] = normalized
        if type(original) is not int or original != normalized:
            actions.append(f"{name}.{axis}: coerced_{original}_to_{normalized}")
    return result


def _normalize_heading(value: Any, name: str, actions: list[str]) -> dict[str, int] | None:
    parsed_string = _parse_structured_value(value)
    if parsed_string is not None:
        value = parsed_string
        actions.append(f"{name}: parsed_string_value")
    if value is None:
        return None
    if isinstance(value, (list, tuple)) and len(value) == 3:
        value = dict(zip(("x", "y", "z"), value))
        actions.append(f"{name}: converted_array_to_object")
    if not isinstance(value, dict) or "x" not in value or "z" not in value:
        actions.append(f"{name}: invalid_value_replaced_with_null")
        return None
    x = _coerce_number(value.get("x"))
    z = _coerce_number(value.get("z"))
    if x is None or z is None or math.hypot(x, z) < 1e-8:
        actions.append(f"{name}: invalid_value_replaced_with_null")
        return None
    candidate = max(
        HEADING_VALUES,
        key=lambda direction: (x * direction[0] + z * direction[2])
        / math.hypot(direction[0], direction[2]),
    )
    result = {"x": candidate[0], "y": 0, "z": candidate[2]}
    if (value.get("x"), value.get("y"), value.get("z")) != candidate:
        actions.append(f"{name}: quantized_to_{candidate}")
    return result


def _coerce_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            return None
    else:
        return None
    return number if math.isfinite(number) else None


def _normalize_label(label: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "_", label.strip().lower()).strip("_")
    return value or "unknown_object"


def _validate_axis_dict(
    value: Any,
    axes: tuple[str, ...],
    allowed: set[Any],
    name: str,
    errors: list[str],
) -> None:
    if not isinstance(value, dict) or set(value) != set(axes):
        errors.append(f"{name}: invalid_fields")
        return
    for axis in axes:
        item = value.get(axis)
        if item not in allowed or (item is not None and type(item) is not int):
            errors.append(f"{name}.{axis}: invalid_value")
