from __future__ import annotations

import sys
import time
from collections.abc import Mapping
from typing import TextIO


class SceneProgress:
    """Render scene-level progress in terminals and redirected log files."""

    def __init__(
        self,
        stage: str,
        total: int,
        *,
        initial: int = 0,
        details: Mapping[str, int] | None = None,
        stream: TextIO | None = None,
        width: int = 28,
    ) -> None:
        if total < 0:
            raise ValueError("total must be non-negative")
        if not 0 <= initial <= total:
            raise ValueError("initial must be between zero and total")
        self.stage = stage
        self.total = total
        self.current = initial
        self.initial = initial
        self.stream = stream or sys.stderr
        self.width = width
        self.started_at = time.monotonic()
        self._last_line_length = 0
        self._closed = False
        self._render(details=details)

    def update(
        self,
        *,
        scene_id: str,
        status: str,
        details: Mapping[str, int] | None = None,
    ) -> None:
        if self._closed:
            return
        self.current = min(self.current + 1, self.total)
        self._render(scene_id=scene_id, status=status, details=details)

    def finish(self, details: Mapping[str, int] | None = None) -> None:
        if self._closed:
            return
        self._render(details=details, finish=True)

    def log(self, message: str) -> None:
        """Print a persistent message without corrupting an active progress line."""
        terminal = bool(getattr(self.stream, "isatty", lambda: False)())
        if terminal and not self._closed and self._last_line_length:
            print(file=self.stream, flush=True)
        print(message, file=self.stream, flush=True)
        self._last_line_length = 0

    def _render(
        self,
        *,
        scene_id: str | None = None,
        status: str | None = None,
        details: Mapping[str, int] | None = None,
        finish: bool = False,
    ) -> None:
        remaining = max(self.total - self.current, 0)
        ratio = self.current / self.total if self.total else 1.0
        filled = min(int(ratio * self.width), self.width)
        bar = "#" * filled + "-" * (self.width - filled)
        elapsed = max(time.monotonic() - self.started_at, 0.0)
        newly_processed = max(self.current - self.initial, 0)
        rate = newly_processed / elapsed if newly_processed and elapsed > 0 else None
        eta = remaining / rate if rate and remaining else None

        parts = [
            f"[evaluation:{self.stage}]",
            f"[{bar}]",
            f"{self.current}/{self.total}",
            f"({ratio * 100:5.1f}%)",
            f"remaining={remaining}",
        ]
        if details:
            parts.extend(f"{key}={value}" for key, value in details.items())
        parts.append(f"elapsed={_duration(elapsed)}")
        if rate is not None:
            parts.append(f"rate={rate:.2f} scene/s")
        if eta is not None:
            parts.append(f"ETA={_duration(eta)}")
        if scene_id:
            parts.append(f"scene={scene_id}")
        if status:
            parts.append(f"status={status}")
        line = " ".join(parts)

        terminal = bool(getattr(self.stream, "isatty", lambda: False)())
        complete = finish or self.current >= self.total
        if terminal:
            padding = " " * max(self._last_line_length - len(line), 0)
            print(f"\r{line}{padding}", end="\n" if complete else "", file=self.stream, flush=True)
            self._last_line_length = len(line)
        else:
            print(line, file=self.stream, flush=True)
        if complete:
            self._closed = True


def _duration(seconds: float) -> str:
    total = max(int(seconds), 0)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:d}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes:d}m{secs:02d}s"
    return f"{secs:d}s"
