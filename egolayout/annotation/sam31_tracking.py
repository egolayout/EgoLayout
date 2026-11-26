"""Resilient session orchestration for SAM3.1 multiplex video tracking."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


LOGGER = logging.getLogger(__name__)


@dataclass
class _LatestMask:
    frame_index: int
    mask: Any


def run_resilient_sam31_tracking(
    *,
    predictor: Any,
    sam31_frame_dir: Path,
    source_frame_indices: list[int],
    labels: list[str],
    output_dir: Path,
    extract_outputs: Callable[[dict[str, Any]], tuple[list[int], Any, list[float | None]]],
    save_mask: Callable[[Any, Path], None],
    np: Any,
    output_prob_threshold: float = 0.5,
    recovery_iou_threshold: float = 0.2,
    recovery_max_frame_gap: int = 8,
    max_recovery_attempts: int = 8,
    max_same_anchor_attempts: int = 1,
    window_size: int = 0,
    initial_box_prompts: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Track all labels and recover from corrupted internal tracker sessions.

    SAM3 object IDs are stable only inside one inference session. On recovery,
    the restarted session overlaps the last successful frame and its local IDs
    are associated to existing global tracks by mask IoU.
    """

    if not source_frame_indices:
        return {"tracks": []}
    if not 0.0 <= recovery_iou_threshold <= 1.0:
        raise ValueError("recovery_iou_threshold must be in [0, 1].")
    if recovery_max_frame_gap < 0:
        raise ValueError("recovery_max_frame_gap must be non-negative.")
    if max_recovery_attempts < 0 or max_same_anchor_attempts < 1:
        raise ValueError("Invalid SAM3 recovery attempt limits.")
    if window_size < 0:
        raise ValueError("window_size must be non-negative.")

    initial_box_prompts = initial_box_prompts or {}
    tracks_by_id: dict[int, dict[str, Any]] = {}
    seen_frames_by_track: dict[int, set[int]] = {}
    latest_masks_by_track: dict[int, _LatestMask] = {}
    next_track_id = 1
    recovery_events: list[dict[str, Any]] = []
    completed_labels: list[str] = []

    for label in labels:
        next_track_id, completed = _track_label(
            predictor=predictor,
            sam31_frame_dir=sam31_frame_dir,
            source_frame_indices=source_frame_indices,
            label=label,
            output_dir=output_dir,
            extract_outputs=extract_outputs,
            save_mask=save_mask,
            np=np,
            output_prob_threshold=output_prob_threshold,
            recovery_iou_threshold=recovery_iou_threshold,
            recovery_max_frame_gap=recovery_max_frame_gap,
            max_recovery_attempts=max_recovery_attempts,
            max_same_anchor_attempts=max_same_anchor_attempts,
            window_size=window_size,
            tracks_by_id=tracks_by_id,
            seen_frames_by_track=seen_frames_by_track,
            latest_masks_by_track=latest_masks_by_track,
            next_track_id=next_track_id,
            recovery_events=recovery_events,
            initial_box_prompt=initial_box_prompts.get(label),
        )
        if completed:
            completed_labels.append(label)

    for track in tracks_by_id.values():
        track["frames"].sort(key=lambda item: int(item["frame_index"]))

    debug_payload = {
        "tracking_mode": "sam3_internal_multiplex",
        "completed_labels": completed_labels,
        "incomplete_labels": [label for label in labels if label not in completed_labels],
        "recovery_iou_threshold": recovery_iou_threshold,
        "recovery_max_frame_gap": recovery_max_frame_gap,
        "max_recovery_attempts": max_recovery_attempts,
        "max_same_anchor_attempts": max_same_anchor_attempts,
        "window_size": window_size,
        "box_prompt_labels": sorted(initial_box_prompts),
        "recovery_events": recovery_events,
    }
    debug_path = output_dir / "sam31_tracking_debug.json"
    debug_path.write_text(json.dumps(debug_payload, indent=2), encoding="utf-8")
    return {"tracks": [tracks_by_id[key] for key in sorted(tracks_by_id)]}


def _track_label(
    *,
    predictor: Any,
    sam31_frame_dir: Path,
    source_frame_indices: list[int],
    label: str,
    output_dir: Path,
    extract_outputs: Callable[[dict[str, Any]], tuple[list[int], Any, list[float | None]]],
    save_mask: Callable[[Any, Path], None],
    np: Any,
    output_prob_threshold: float,
    recovery_iou_threshold: float,
    recovery_max_frame_gap: int,
    max_recovery_attempts: int,
    max_same_anchor_attempts: int,
    window_size: int,
    tracks_by_id: dict[int, dict[str, Any]],
    seen_frames_by_track: dict[int, set[int]],
    latest_masks_by_track: dict[int, _LatestMask],
    next_track_id: int,
    recovery_events: list[dict[str, Any]],
    initial_box_prompt: dict[str, Any] | None,
) -> tuple[int, bool]:
    num_frames = len(source_frame_indices)
    anchor_frame = 0
    total_recoveries = 0
    attempts_at_anchor = 0

    while anchor_frame < num_frames:
        target_end = (
            min(num_frames - 1, anchor_frame + window_size - 1)
            if window_size > 0
            else num_frames - 1
        )
        session_id: str | None = None
        local_to_global: dict[int, int] = {}
        last_successful_frame = anchor_frame - 1
        failure: Exception | None = None

        LOGGER.info(
            "Starting SAM3.1 tracking session for prompt %s at frame %d (target_end=%d)",
            label,
            anchor_frame,
            target_end,
        )
        try:
            response = predictor.handle_request(
                request={
                    "type": "start_session",
                    "resource_path": str(sam31_frame_dir),
                }
            )
            session_id = str(response["session_id"])
            add_request = {
                "type": "add_prompt",
                "session_id": session_id,
                "frame_index": anchor_frame,
                "text": label,
                "output_prob_thresh": output_prob_threshold,
            }
            if anchor_frame == 0 and initial_box_prompt is not None:
                add_request.update(
                    {
                        "bounding_boxes": initial_box_prompt["bounding_boxes"],
                        "bounding_box_labels": initial_box_prompt["bounding_box_labels"],
                    }
                )
            add_response = predictor.handle_request(request=add_request)
            response_frame = int(add_response.get("frame_index", anchor_frame))
            next_track_id = _append_outputs(
                outputs=add_response.get("outputs", {}),
                sequential_frame_index=response_frame,
                source_frame_indices=source_frame_indices,
                label=label,
                output_dir=output_dir,
                extract_outputs=extract_outputs,
                save_mask=save_mask,
                np=np,
                recovery_iou_threshold=recovery_iou_threshold,
                recovery_max_frame_gap=recovery_max_frame_gap,
                tracks_by_id=tracks_by_id,
                seen_frames_by_track=seen_frames_by_track,
                latest_masks_by_track=latest_masks_by_track,
                local_to_global=local_to_global,
                next_track_id=next_track_id,
            )
            last_successful_frame = max(last_successful_frame, response_frame)

            for stream_response in predictor.handle_stream_request(
                request={
                    "type": "propagate_in_video",
                    "session_id": session_id,
                    "propagation_direction": "forward",
                    "start_frame_index": anchor_frame,
                    "max_frame_num_to_track": target_end - anchor_frame,
                    "output_prob_thresh": output_prob_threshold,
                }
            ):
                response_frame = int(stream_response["frame_index"])
                if response_frame < anchor_frame or response_frame > target_end:
                    continue
                next_track_id = _append_outputs(
                    outputs=stream_response.get("outputs", {}),
                    sequential_frame_index=response_frame,
                    source_frame_indices=source_frame_indices,
                    label=label,
                    output_dir=output_dir,
                    extract_outputs=extract_outputs,
                    save_mask=save_mask,
                    np=np,
                    recovery_iou_threshold=recovery_iou_threshold,
                    recovery_max_frame_gap=recovery_max_frame_gap,
                    tracks_by_id=tracks_by_id,
                    seen_frames_by_track=seen_frames_by_track,
                    latest_masks_by_track=latest_masks_by_track,
                    local_to_global=local_to_global,
                    next_track_id=next_track_id,
                )
                last_successful_frame = max(last_successful_frame, response_frame)
        except Exception as exc:  # session state is discarded below before retry
            failure = exc
            LOGGER.exception(
                "SAM3.1 session failed for prompt %s from anchor frame %d",
                label,
                anchor_frame,
            )
        finally:
            if session_id is not None:
                try:
                    predictor.handle_request(
                        request={
                            "type": "close_session",
                            "session_id": session_id,
                            "clear_cache_threshold": 0,
                        }
                    )
                except Exception as close_exc:
                    LOGGER.warning("Failed to close SAM3.1 session %s: %s", session_id, close_exc)

        if (
            failure is not None
            and _is_cuda_oom(failure)
            and last_successful_frame <= anchor_frame
        ):
            raise failure

        if failure is None:
            attempts_at_anchor = 0
            if target_end >= num_frames - 1:
                return next_track_id, True
            anchor_frame = target_end
            continue

        total_recoveries += 1
        attempts_at_anchor += 1
        event = {
            "label": label,
            "anchor_frame": anchor_frame,
            "last_successful_frame": last_successful_frame,
            "attempt": total_recoveries,
            "error_type": type(failure).__name__,
            "error": str(failure),
        }
        recovery_events.append(event)
        LOGGER.warning(
            "SAM3.1 tracker state failed for %s at/after frame %d; last successful frame=%d: %s",
            label,
            anchor_frame,
            last_successful_frame,
            failure,
        )
        if total_recoveries > max_recovery_attempts:
            LOGGER.error(
                "Stopping prompt %s after %d recovery attempts; preserving completed track masks",
                label,
                max_recovery_attempts,
            )
            return next_track_id, False

        if last_successful_frame > anchor_frame:
            anchor_frame = last_successful_frame
            attempts_at_anchor = 0
        elif attempts_at_anchor >= max_same_anchor_attempts:
            anchor_frame += 1
            attempts_at_anchor = 0

    return next_track_id, True


def _append_outputs(
    *,
    outputs: dict[str, Any],
    sequential_frame_index: int,
    source_frame_indices: list[int],
    label: str,
    output_dir: Path,
    extract_outputs: Callable[[dict[str, Any]], tuple[list[int], Any, list[float | None]]],
    save_mask: Callable[[Any, Path], None],
    np: Any,
    recovery_iou_threshold: float,
    recovery_max_frame_gap: int,
    tracks_by_id: dict[int, dict[str, Any]],
    seen_frames_by_track: dict[int, set[int]],
    latest_masks_by_track: dict[int, _LatestMask],
    local_to_global: dict[int, int],
    next_track_id: int,
) -> int:
    if sequential_frame_index < 0 or sequential_frame_index >= len(source_frame_indices):
        raise ValueError(f"SAM3.1 returned out-of-range frame_index={sequential_frame_index}.")
    source_frame_index = source_frame_indices[sequential_frame_index]
    object_ids, masks, scores = extract_outputs(outputs)

    valid_indices = [index for index in range(len(object_ids)) if bool(np.any(masks[index]))]
    _associate_unmapped_objects(
        object_ids=object_ids,
        masks=masks,
        valid_indices=valid_indices,
        frame_index=source_frame_index,
        label=label,
        recovery_iou_threshold=recovery_iou_threshold,
        recovery_max_frame_gap=recovery_max_frame_gap,
        tracks_by_id=tracks_by_id,
        latest_masks_by_track=latest_masks_by_track,
        local_to_global=local_to_global,
        np=np,
    )

    for mask_index in valid_indices:
        local_object_id = int(object_ids[mask_index])
        track_id = local_to_global.get(local_object_id)
        if track_id is None:
            track_id = next_track_id
            next_track_id += 1
            local_to_global[local_object_id] = track_id
            tracks_by_id[track_id] = {"track_id": track_id, "label": label, "frames": []}
            seen_frames_by_track[track_id] = set()

        mask = np.asarray(masks[mask_index], dtype=bool)
        latest_masks_by_track[track_id] = _LatestMask(
            frame_index=source_frame_index,
            mask=mask.copy(),
        )
        if source_frame_index in seen_frames_by_track[track_id]:
            continue

        mask_path = output_dir / "masks" / f"frame_{source_frame_index:06d}_track_{track_id}.png"
        save_mask(mask, mask_path)
        score = scores[mask_index] if mask_index < len(scores) else None
        tracks_by_id[track_id]["frames"].append(
            {
                "frame_index": source_frame_index,
                "mask_path": str(mask_path.relative_to(output_dir)),
                "score": None if score is None else float(score),
            }
        )
        seen_frames_by_track[track_id].add(source_frame_index)
    return next_track_id


def _associate_unmapped_objects(
    *,
    object_ids: list[int],
    masks: Any,
    valid_indices: list[int],
    frame_index: int,
    label: str,
    recovery_iou_threshold: float,
    recovery_max_frame_gap: int,
    tracks_by_id: dict[int, dict[str, Any]],
    latest_masks_by_track: dict[int, _LatestMask],
    local_to_global: dict[int, int],
    np: Any,
) -> None:
    unmapped_indices = [
        index for index in valid_indices if int(object_ids[index]) not in local_to_global
    ]
    if not unmapped_indices:
        return

    already_assigned = set(local_to_global.values())
    pairs: list[tuple[float, int, int]] = []
    for mask_index in unmapped_indices:
        mask = np.asarray(masks[mask_index], dtype=bool)
        local_object_id = int(object_ids[mask_index])
        for track_id, latest in latest_masks_by_track.items():
            if track_id in already_assigned:
                continue
            if tracks_by_id[track_id]["label"] != label:
                continue
            frame_gap = frame_index - latest.frame_index
            if frame_gap < 0 or frame_gap > recovery_max_frame_gap:
                continue
            iou = _mask_iou(mask, latest.mask, np=np)
            if iou >= recovery_iou_threshold:
                pairs.append((iou, local_object_id, track_id))

    used_local_ids: set[int] = set()
    used_track_ids: set[int] = set()
    for _, local_object_id, track_id in sorted(pairs, reverse=True):
        if local_object_id in used_local_ids or track_id in used_track_ids:
            continue
        local_to_global[local_object_id] = track_id
        used_local_ids.add(local_object_id)
        used_track_ids.add(track_id)


def _mask_iou(left: Any, right: Any, np: Any) -> float:
    left = np.asarray(left, dtype=bool)
    right = np.asarray(right, dtype=bool)
    if left.shape != right.shape:
        return 0.0
    union = int(np.logical_or(left, right).sum())
    if union == 0:
        return 0.0
    intersection = int(np.logical_and(left, right).sum())
    return float(intersection / union)


def _is_cuda_oom(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    message = str(exc).lower()
    return "outofmemory" in name or "cuda out of memory" in message
