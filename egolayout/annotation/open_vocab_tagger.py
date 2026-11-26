"""Open-vocabulary image tagging helpers for automatic SAM text prompts."""

from __future__ import annotations

import ast
import json
import logging
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


LOGGER = logging.getLogger(__name__)

DEFAULT_TAGGER_CSV = Path("data/video_2_multi-view-frames.csv")
DEFAULT_RAM_PLUS_REPO = Path("third_party/recognize-anything")
DEFAULT_RAM_PLUS_MODEL = Path("checkpoints/RAM++/ram_plus_swin_large_14m.pth")
DEFAULT_RAM_PLUS_IMAGE_SIZE = 384
TAG_FILTER_VERSION = 3
DEFAULT_MAX_TAGS = 12
DEFAULT_MIN_COUNT = 1
DEFAULT_MIN_CONFIDENCE = 0.68
DEFAULT_NUM_FRAMES = 4
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class TaggerDependencies:
    """Runtime imports required by RAM++ inference."""

    Image: Any
    torch: Any
    get_transform: Any
    inference_ram: Any
    ram_plus: Any


class _TaggerCsvUnavailableError(FileNotFoundError):
    pass


class _VideoNotConfiguredError(ValueError):
    pass


def run_auto_text_prompt(
    *,
    video_path: Path | str,
    csv_path: Path | str = DEFAULT_TAGGER_CSV,
    output_dir: Path | str | None = None,
    backend: str = "ram_plus",
    model_path: Path | str = DEFAULT_RAM_PLUS_MODEL,
    repo_path: Path | str | None = DEFAULT_RAM_PLUS_REPO,
    image_size: int = DEFAULT_RAM_PLUS_IMAGE_SIZE,
    max_tags: int = DEFAULT_MAX_TAGS,
    min_count: int = DEFAULT_MIN_COUNT,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    frame_dir: Path | str | None = None,
    num_frames: int = DEFAULT_NUM_FRAMES,
    seed_prompt: str = "",
    image_paths: list[Path] | None = None,
) -> dict[str, Any]:
    """Predict image tags from selected multi-view frames and build a SAM prompt."""

    if backend != "ram_plus":
        raise ValueError(f"Unsupported open-vocabulary tagger backend: {backend}")
    if max_tags < 1:
        raise ValueError("max_tags must be greater than or equal to 1.")
    if min_count < 1:
        raise ValueError("min_count must be greater than or equal to 1.")
    if not 0.0 <= min_confidence <= 1.0:
        raise ValueError("min_confidence must be in [0, 1].")
    if num_frames < 1:
        raise ValueError("num_frames must be greater than or equal to 1.")

    video_path = Path(video_path)
    csv_path = Path(csv_path)
    model_path = Path(model_path)
    output_path = Path(output_dir) if output_dir is not None else None
    if image_paths is None:
        image_paths, image_source = select_tagger_image_paths(
            csv_path=csv_path,
            video_path=video_path,
            frame_dir=frame_dir,
            num_frames=num_frames,
        )
    else:
        image_paths = [Path(path).resolve(strict=True) for path in image_paths]
        if not image_paths:
            raise ValueError("Provide at least one RGB image for RAM++.")
        image_source = "selected_views"

    deps = _load_ram_plus_dependencies(repo_path=repo_path)
    seed_labels = _split_prompt_labels(seed_prompt)
    prompt_result = _run_ram_plus_on_images(
        image_paths=image_paths,
        deps=deps,
        model_path=model_path,
        image_size=image_size,
        max_tags=max_tags,
        min_count=min_count,
        min_confidence=min_confidence,
        allow_empty=bool(seed_labels),
    )
    if seed_labels:
        prompt_result = _merge_seed_labels(
            prompt_result=prompt_result,
            seed_labels=seed_labels,
        )
    parameters = {
        "image_size": image_size,
        "max_tags": max_tags,
        "min_count": min_count,
        "min_confidence": min_confidence,
        "num_frames": num_frames,
    }
    if seed_labels:
        parameters["seed_labels"] = seed_labels
    payload = {
        "backend": backend,
        "filter_version": TAG_FILTER_VERSION,
        "score_type": "sigmoid_classification_logit",
        "parameters": parameters,
        "video": video_path.name,
        "video_path": str(video_path.resolve(strict=False)),
        "csv_path": str(csv_path),
        "model_path": str(model_path),
        "image_source": image_source,
        "image_paths": [str(path) for path in image_paths],
        "image_signatures": [_path_signature(path) for path in image_paths],
        **prompt_result,
    }
    if output_path is not None:
        output_path.mkdir(parents=True, exist_ok=True)
        with (output_path / "auto_text_prompt.json").open("w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2)
    return payload


def select_tagger_image_paths(
    *,
    csv_path: Path | str,
    video_path: Path | str,
    frame_dir: Path | str | None,
    num_frames: int = DEFAULT_NUM_FRAMES,
) -> tuple[list[Path], str]:
    """Use configured multi-view images or uniformly sample extracted frames."""

    try:
        return (
            resolve_tagger_image_paths(csv_path=csv_path, video_path=video_path),
            "csv",
        )
    except (_TaggerCsvUnavailableError, _VideoNotConfiguredError) as exc:
        if frame_dir is None:
            raise exc
        LOGGER.info(
            "No CSV tagger views configured for %s; sampling Stage 1 frames from %s",
            Path(video_path).name,
            frame_dir,
        )
        return sample_tagger_frames(frame_dir=frame_dir, num_frames=num_frames), "stage1_uniform"


def sample_tagger_frames(
    *, frame_dir: Path | str, num_frames: int = DEFAULT_NUM_FRAMES
) -> list[Path]:
    """Uniformly sample up to num_frames images from a frame directory."""

    if num_frames < 1:
        raise ValueError("num_frames must be greater than or equal to 1.")
    frame_dir = Path(frame_dir)
    paths = (
        sorted(
            path
            for path in frame_dir.iterdir()
            if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
        )
        if frame_dir.is_dir()
        else []
    )
    if not paths:
        raise FileNotFoundError(
            f"No tagger images found in Stage 1 frame directory: {frame_dir}"
        )
    if len(paths) <= num_frames:
        return paths
    if num_frames == 1:
        return [paths[len(paths) // 2]]
    indices = [
        round(index * (len(paths) - 1) / (num_frames - 1))
        for index in range(num_frames)
    ]
    return [paths[index] for index in indices]


def resolve_tagger_image_paths(
    *, csv_path: Path | str, video_path: Path | str
) -> list[Path]:
    """Read the video-to-image CSV and return image paths for video_path."""

    csv_path = Path(csv_path)
    video_name = Path(video_path).name
    if not csv_path.exists():
        raise _TaggerCsvUnavailableError(
            f"Open-vocabulary tagger CSV does not exist: {csv_path}"
        )

    rows: list[tuple[str, str]] = []
    with csv_path.open("r", encoding="utf-8") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line or "," not in line:
                continue
            name, image_list = line.split(",", 1)
            rows.append((name.strip(), image_list.strip()))

    for row_video_name, image_list_text in rows:
        if row_video_name != video_name:
            continue
        parsed = ast.literal_eval(image_list_text)
        if not isinstance(parsed, list):
            raise ValueError(f"Expected a list of image paths for video {video_name!r}.")
        image_paths = [_resolve_csv_image_path(csv_path.parent, value) for value in parsed]
        missing = [str(path) for path in image_paths if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Tagger image paths do not exist: {missing}")
        invalid = [
            str(path)
            for path in image_paths
            if path.suffix.lower() not in _IMAGE_SUFFIXES
        ]
        if invalid:
            raise ValueError(f"Unsupported tagger image extensions: {invalid}")
        if not image_paths:
            raise ValueError(f"No tagger images configured for video {video_name!r}.")
        return image_paths

    available = [row_video_name for row_video_name, _ in rows]
    raise _VideoNotConfiguredError(
        f"Could not find video {video_name!r} in {csv_path}. Available videos: {available}"
    )


def build_prompt_from_tag_outputs(
    tag_outputs: list[str],
    *,
    max_tags: int = DEFAULT_MAX_TAGS,
    min_count: int = DEFAULT_MIN_COUNT,
) -> dict[str, Any]:
    """Merge legacy unscored RAM strings without semantic aliasing or blacklists."""

    scored_outputs = [
        [
            {"label": raw_tag, "confidence": 1.0}
            for raw_tag in output.split("|")
        ]
        for output in tag_outputs
    ]
    return build_prompt_from_scored_outputs(
        scored_outputs,
        max_tags=max_tags,
        min_count=min_count,
        min_confidence=0.0,
    )


def build_prompt_from_scored_outputs(
    scored_tag_outputs: list[list[dict[str, Any]]],
    *,
    max_tags: int = DEFAULT_MAX_TAGS,
    min_count: int = DEFAULT_MIN_COUNT,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> dict[str, Any]:
    """Aggregate exact RAM++ labels using sigmoid classification scores."""

    if max_tags < 1:
        raise ValueError("max_tags must be greater than or equal to 1.")
    if min_count < 1:
        raise ValueError("min_count must be greater than or equal to 1.")
    if not 0.0 <= min_confidence <= 1.0:
        raise ValueError("min_confidence must be in [0, 1].")

    scores_by_label: dict[str, list[float]] = defaultdict(list)
    first_seen: dict[str, tuple[int, int]] = {}
    per_image_tags: list[list[str]] = []
    per_image_tag_scores: list[dict[str, float]] = []
    for image_index, predictions in enumerate(scored_tag_outputs):
        image_scores: dict[str, float] = {}
        image_order: list[str] = []
        for tag_index, prediction in enumerate(predictions):
            label = normalize_tag(str(prediction.get("label", "")))
            confidence = float(prediction.get("confidence", 0.0))
            if not label or not 0.0 <= confidence <= 1.0:
                continue
            if confidence < min_confidence:
                continue
            if label not in image_scores:
                image_order.append(label)
                first_seen.setdefault(label, (image_index, tag_index))
            image_scores[label] = max(image_scores.get(label, 0.0), confidence)
        for label in image_order:
            scores_by_label[label].append(image_scores[label])
        per_image_tags.append(image_order)
        per_image_tag_scores.append(
            {label: float(image_scores[label]) for label in image_order}
        )

    statistics = {
        label: {
            "count": len(scores),
            "mean_confidence": float(sum(scores) / len(scores)),
            "max_confidence": float(max(scores)),
        }
        for label, scores in scores_by_label.items()
    }
    ordered = sorted(
        statistics,
        key=lambda label: (
            -statistics[label]["mean_confidence"],
            -statistics[label]["max_confidence"],
            -statistics[label]["count"],
            first_seen[label],
            label,
        ),
    )
    selected = [
        label for label in ordered if statistics[label]["count"] >= min_count
    ][:max_tags]
    return {
        "text_prompt": ". ".join(selected) + ("." if selected else ""),
        "labels": selected,
        "tag_counts": {label: statistics[label]["count"] for label in ordered},
        "tag_confidences": {label: statistics[label] for label in ordered},
        "per_image_tags": per_image_tags,
        "per_image_tag_scores": per_image_tag_scores,
    }


def _split_prompt_labels(prompt: str) -> list[str]:
    labels: list[str] = []
    for value in prompt.split("."):
        label = normalize_tag(value)
        if label and label not in labels:
            labels.append(label)
    return labels


def _merge_seed_labels(
    *,
    prompt_result: dict[str, Any],
    seed_labels: list[str],
) -> dict[str, Any]:
    """Prepend trusted dataset labels without weakening RAM confidence filtering."""

    ram_labels = [str(label) for label in prompt_result.get("labels", [])]
    merged = list(seed_labels)
    merged.extend(label for label in ram_labels if label not in merged)
    result = dict(prompt_result)
    result["ram_labels"] = ram_labels
    result["seed_labels"] = list(seed_labels)
    result["labels"] = merged
    result["text_prompt"] = ". ".join(merged) + ("." if merged else "")
    return result


def normalize_tag(value: str) -> str:
    """Normalize formatting without making semantic equivalence assumptions."""

    label = " ".join(value.strip().lower().replace("_", " ").split())
    return label.strip(".,;:")


def _run_ram_plus_on_images(
    *,
    image_paths: list[Path],
    deps: TaggerDependencies,
    model_path: Path,
    image_size: int,
    max_tags: int,
    min_count: int,
    min_confidence: float,
    allow_empty: bool = False,
) -> dict[str, Any]:
    if not model_path.exists():
        raise FileNotFoundError(f"RAM++ checkpoint does not exist: {model_path}")

    torch = deps.torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = deps.get_transform(image_size=image_size)
    model = deps.ram_plus(
        pretrained=str(model_path),
        image_size=image_size,
        vit="swin_l",
    )
    model.eval()
    model = model.to(device)

    tag_outputs: list[str] = []
    chinese_tag_outputs: list[str] = []
    scored_tag_outputs: list[list[dict[str, Any]]] = []
    with torch.no_grad():
        for image_path in image_paths:
            image = deps.Image.open(image_path).convert("RGB")
            tensor = transform(image).unsqueeze(0).to(device)
            english, chinese, scored_tags = _infer_ram_with_scores(
                tensor=tensor,
                model=model,
                deps=deps,
            )
            tag_outputs.append(english)
            chinese_tag_outputs.append(chinese)
            scored_tag_outputs.append(scored_tags)
            LOGGER.info(
                "RAM++ tags for %s above confidence %.3f: %s",
                image_path,
                min_confidence,
                " | ".join(
                    normalize_tag(item["label"])
                    for item in scored_tags
                    if float(item["confidence"]) >= min_confidence
                ),
            )

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    prompt_result = build_prompt_from_scored_outputs(
        scored_tag_outputs,
        max_tags=max_tags,
        min_count=min_count,
        min_confidence=min_confidence,
    )
    prompt_result["raw_tag_outputs"] = tag_outputs
    prompt_result["raw_chinese_tag_outputs"] = chinese_tag_outputs
    prompt_result["raw_scored_tag_outputs"] = [
        [
            item
            for item in predictions
            if float(item["confidence"]) >= min_confidence
        ]
        for predictions in scored_tag_outputs
    ]
    if not prompt_result["labels"] and not allow_empty:
        raise ValueError(
            "RAM++ did not produce any labels that satisfy tagger_min_confidence "
            f"({min_confidence}) and tagger_min_count ({min_count})."
        )
    return prompt_result


def _infer_ram_with_scores(
    *, tensor: Any, model: Any, deps: TaggerDependencies
) -> tuple[str, str, list[dict[str, Any]]]:
    """Capture RAM++ classification logits while using official inference."""

    captured_logits: list[Any] = []

    def capture_logits(_module: Any, _inputs: Any, output: Any) -> None:
        captured_logits.append(output.detach())

    handle = model.fc.register_forward_hook(capture_logits)
    try:
        result = deps.inference_ram(tensor, model)
    finally:
        handle.remove()
    if not captured_logits:
        raise RuntimeError(
            "RAM++ classification logits were not produced by generate_tag()."
        )

    english = _coerce_inference_output(result[0])
    chinese = _coerce_inference_output(result[1]) if len(result) > 1 else ""
    logits = captured_logits[-1]
    if logits.ndim == 3 and logits.shape[-1] == 1:
        logits = logits.squeeze(-1)
    probabilities = deps.torch.sigmoid(logits).float().cpu()
    if probabilities.ndim != 2 or probabilities.shape[0] != 1:
        raise ValueError(
            "Expected RAM++ classifier output with shape [1,C] or [1,C,1], "
            f"got {tuple(captured_logits[-1].shape)}."
        )
    tag_list = list(model.tag_list)
    if probabilities.shape[1] != len(tag_list):
        raise ValueError(
            "RAM++ logit count does not match its tag list: "
            f"{probabilities.shape[1]} vs {len(tag_list)}."
        )
    deleted = {int(index) for index in getattr(model, "delete_tag_index", [])}
    scored_tags = [
        {
            "label": str(label),
            "confidence": float(probabilities[0, index].item()),
        }
        for index, label in enumerate(tag_list)
        if index not in deleted
    ]
    return english, chinese, scored_tags


def _path_signature(path: Path) -> dict[str, Any]:
    resolved = path.resolve(strict=False)
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def _load_ram_plus_dependencies(
    repo_path: Path | str | None,
) -> TaggerDependencies:
    if repo_path is not None:
        path = Path(repo_path)
        if path.exists():
            sys.path.insert(0, str(path.resolve()))

    try:
        import torch
        from PIL import Image
        from ram import get_transform
        from ram import inference_ram
        from ram.models import ram_plus
    except ImportError as exc:
        raise ImportError(
            "RAM++ is not installed. Install the official recognize-anything repo "
            "into the current environment or place it at third_party/recognize-anything."
        ) from exc

    return TaggerDependencies(
        Image=Image,
        torch=torch,
        get_transform=get_transform,
        inference_ram=inference_ram,
        ram_plus=ram_plus,
    )


def _resolve_csv_image_path(csv_dir: Path, value: object) -> Path:
    if not isinstance(value, str):
        raise ValueError(
            f"Image path entries must be strings, got {type(value).__name__}."
        )
    path = Path(value)
    if path.is_absolute():
        return path
    candidate_from_cwd = Path.cwd() / path
    if candidate_from_cwd.exists():
        return candidate_from_cwd
    return csv_dir / path


def _coerce_inference_output(value: Any) -> str:
    if isinstance(value, list):
        return str(value[0]) if value else ""
    return str(value)
