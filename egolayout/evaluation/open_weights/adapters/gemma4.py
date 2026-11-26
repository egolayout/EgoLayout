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
) -> dict[str, Any]:
    del repo_path
    return run_hf_chat(
        model_path=model_path,
        image_paths=image_paths,
        system_prompt=system_prompt,
        prompt=prompt,
        generation=generation,
        device=device,
        model_class_name="AutoModelForMultimodalLM",
        template_kwargs={"enable_thinking": False},
        suppress_pad_token=True,
        generation_overrides={
            "do_sample": True,
            "temperature": 1.0,
            "top_k": 64,
            "top_p": 0.95,
        },
        model_dtype="float32",
    )
