"""Frame extraction utilities for the Video Object 3D Graph pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _load_cv2() -> Any:
    """Import OpenCV with a project-specific error message.

    Returns:
        Any: The imported ``cv2`` module.

    Raises:
        ImportError: Raised when OpenCV is not installed in the active Python
        environment.
    """

    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "OpenCV is required for frame extraction. Install it with "
            "`pip install opencv-python`."
        ) from exc
    return cv2


def _validate_sampling_args(frame_stride: int, max_frames: int | None) -> None:
    """Validate frame sampling arguments.

    Args:
        frame_stride (int): Positive interval between saved frames.
        max_frames (int | None): Optional positive cap on saved frames.

    Returns:
        None: Validation completes silently when arguments are valid.

    Raises:
        ValueError: Raised when ``frame_stride`` or ``max_frames`` is invalid.
    """

    if not isinstance(frame_stride, int) or isinstance(frame_stride, bool):
        raise ValueError("frame_stride must be a positive integer.")
    if frame_stride < 1:
        raise ValueError("frame_stride must be greater than or equal to 1.")

    if max_frames is not None:
        if not isinstance(max_frames, int) or isinstance(max_frames, bool):
            raise ValueError("max_frames must be a positive integer or None.")
        if max_frames < 1:
            raise ValueError("max_frames must be greater than or equal to 1.")


def _timestamp_seconds(frame_index: int, fps: float, capture: Any, cv2: Any) -> float:
    """Compute a timestamp for a decoded frame.

    Args:
        frame_index (int): Zero-based source video frame index.
        fps (float): Frames per second reported by OpenCV.
        capture (Any): Active OpenCV ``VideoCapture`` object.
        cv2 (Any): Imported ``cv2`` module.

    Returns:
        float: Timestamp in seconds. FPS-derived timestamps are preferred
        because ``CAP_PROP_POS_MSEC`` can be backend-dependent.
    """

    if fps > 0:
        return frame_index / fps

    timestamp_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
    if timestamp_ms and timestamp_ms > 0:
        return timestamp_ms / 1000.0
    return 0.0


def extract_frames(
    video_path: Path,
    output_dir: Path,
    frame_stride: int = 1,
    max_frames: int | None = None,
    frame_interval: int | None = None,
) -> list[dict[str, Any]]:
    """Extract frames from an RGB video.

    Args:
        video_path (Path): Path to the input RGB video file. The path must
            exist and point to a file OpenCV can open.
        output_dir (Path): Directory where extracted JPEG frames and
            ``frame_meta.json`` will be written. In the default project
            pipeline this should be ``outputs/frames``.
        frame_stride (int): Positive sampling stride. A value of ``1`` saves
            every frame, ``10`` saves frame indices ``0, 10, 20, ...``, and so
            on.
        max_frames (int | None): Optional positive cap on the number of frames
            to save. ``None`` means there is no explicit cap.
        frame_interval (int | None): Backward-compatible alias for
            ``frame_stride``. If supplied together with a non-default
            ``frame_stride``, both values must match.

    Returns:
        list[dict[str, Any]]: Metadata for all saved frames. Each item has the
        schema ``{"frame_index": int, "timestamp": float, "image_path": str}``,
        where ``image_path`` is the saved JPEG file name relative to
        ``output_dir``.

    Raises:
        FileNotFoundError: Raised when ``video_path`` does not exist.
        ValueError: Raised when sampling arguments are invalid.
        ImportError: Raised when OpenCV is not installed.
        OSError: Raised when OpenCV cannot open the video or cannot write an
        extracted frame.

    Notes:
        The function streams through the video using OpenCV and stores only
        metadata for saved frames in memory. Skipped frames are advanced with
        ``VideoCapture.grab()`` to avoid decoding every frame where the backend
        supports it.
    """

    if frame_interval is not None:
        if frame_stride != 1 and frame_stride != frame_interval:
            raise ValueError("frame_stride and frame_interval must match when both are set.")
        frame_stride = frame_interval

    _validate_sampling_args(frame_stride=frame_stride, max_frames=max_frames)

    video_path = Path(video_path)
    output_dir = Path(output_dir)

    if not video_path.exists():
        raise FileNotFoundError(f"Video file does not exist: {video_path}")
    if not video_path.is_file():
        raise FileNotFoundError(f"Video path is not a file: {video_path}")

    cv2 = _load_cv2()
    output_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(video_path))
    frame_meta: list[dict[str, Any]] = []

    try:
        if not capture.isOpened():
            raise OSError(f"Failed to open video file: {video_path}")

        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_index = 0

        while True:
            should_save = frame_index % frame_stride == 0

            if should_save:
                success, frame = capture.read()
                if not success:
                    break

                image_name = f"frame_{frame_index:06d}.jpg"
                image_path = output_dir / image_name
                if not cv2.imwrite(str(image_path), frame):
                    raise OSError(f"Failed to write extracted frame: {image_path}")

                frame_meta.append(
                    {
                        "frame_index": frame_index,
                        "timestamp": _timestamp_seconds(
                            frame_index=frame_index,
                            fps=fps,
                            capture=capture,
                            cv2=cv2,
                        ),
                        "image_path": image_name,
                    }
                )

                if max_frames is not None and len(frame_meta) >= max_frames:
                    break
            else:
                success = capture.grab()
                if not success:
                    break

            frame_index += 1
    finally:
        capture.release()

    meta_path = output_dir / "frame_meta.json"
    with meta_path.open("w", encoding="utf-8") as file:
        json.dump(frame_meta, file, indent=2)

    return frame_meta
