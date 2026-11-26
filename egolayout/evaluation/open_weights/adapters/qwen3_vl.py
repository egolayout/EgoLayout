from __future__ import annotations

from pathlib import Path
from typing import Any

from .hf_chat import run_hf_chat


def run(
    *,
    model_path: Path,
    repo_path: Path | None,
    image_paths: list[Path],
    system_prompt: str,
    prompt: str,
    generation: dict[str, Any],
    device: str,
    processor_max_pixels: int = 602_112,
    attn_implementation: str = "sdpa",
) -> dict[str, Any]:
    del repo_path
    return run_hf_chat(
        model_path=model_path,
        image_paths=image_paths,
        system_prompt=system_prompt,
        prompt=prompt,
        generation=generation,
        device=device,
        model_class_name="Qwen3VLForConditionalGeneration",
        processor_kwargs={"max_pixels": processor_max_pixels},
        attn_implementation=attn_implementation,
    )
