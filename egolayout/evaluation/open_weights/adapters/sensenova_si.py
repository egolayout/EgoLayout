from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from .device import device_map_mode, inference_device_map, model_input_device


def load_official_utils(repo_path: Path) -> Any:
    utils_path = repo_path / "sensenova_si" / "utils.py"
    spec = importlib.util.spec_from_file_location(
        "open_weight_bench_sensenova_utils",
        utils_path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load SenseNova-SI utilities from {utils_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_SENSENOVA_RUNTIME_CACHE: dict[tuple[str, str, str], tuple[Any, ...]] = {}


def _load_sensenova_runtime(
    model_path: Path, repo_path: Path, device: str
) -> tuple[Any, ...]:
    import torch
    from transformers import AutoModel, AutoTokenizer

    cache_key = (str(model_path.resolve()), str(repo_path.resolve()), device)
    cached = _SENSENOVA_RUNTIME_CACHE.get(cache_key)
    if cached is not None:
        return cached

    official_utils = load_official_utils(repo_path)
    device_map = inference_device_map(device)
    bf16_supported = torch.cuda.is_bf16_supported()
    native_bf16_supported = torch.cuda.is_bf16_supported(
        including_emulation=False
    )
    inference_dtype = torch.bfloat16 if bf16_supported else torch.float32
    bf16_mode = (
        "native"
        if native_bf16_supported
        else "emulated" if bf16_supported else "unavailable"
    )
    code_revision = model_path.name if len(model_path.name) == 40 else None
    model = AutoModel.from_pretrained(
        model_path,
        dtype=inference_dtype,
        attn_implementation="eager",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        device_map=device_map,
        local_files_only=True,
        code_revision=code_revision,
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        use_fast=False,
        local_files_only=True,
        code_revision=code_revision,
        fix_mistral_regex=True,
    )
    runtime = (
        official_utils,
        model,
        tokenizer,
        model_input_device(model, device),
        inference_dtype,
        bf16_mode,
        device_map,
        code_revision,
    )
    _SENSENOVA_RUNTIME_CACHE[cache_key] = runtime
    return runtime

def build_multi_image_prompt(prompt: str, image_count: int) -> str:
    if image_count < 1:
        raise ValueError("SenseNova-SI requires at least one image")
    return "".join(
        f"Image-{index}: <image>\n" for index in range(1, image_count + 1)
    ) + prompt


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
    if repo_path is None or not repo_path.is_dir():
        raise FileNotFoundError(f"SenseNova-SI official repository is missing: {repo_path}")
    if not model_path.is_dir():
        raise FileNotFoundError(f"SenseNova-SI model directory is missing: {model_path}")
    if not image_paths:
        raise ValueError("SenseNova-SI requires at least one image")
    import torch

    (
        official_utils,
        model,
        tokenizer,
        input_device,
        inference_dtype,
        bf16_mode,
        device_map,
        code_revision,
    ) = _load_sensenova_runtime(model_path, repo_path, device)

    max_per_image = max(1, min(6, 64 // len(image_paths)))
    pixel_values_list = [
        official_utils.load_image(path, max_num=max_per_image).to(
            device=input_device,
            dtype=inference_dtype,
        )
        for path in image_paths
    ]
    num_patches_list = [int(item.shape[0]) for item in pixel_values_list]
    pixel_values = torch.cat(pixel_values_list, dim=0)
    instruction = system_prompt + "\n\n" + prompt
    question = build_multi_image_prompt(instruction, len(image_paths))
    generation_config = {
        "do_sample": False,
        "num_beams": int(generation.get("num_beams", 1)),
        "max_new_tokens": int(generation.get("max_new_tokens", 1024)),
    }
    with torch.inference_mode():
        response = model.chat(
            tokenizer,
            pixel_values=pixel_values,
            num_patches_list=num_patches_list,
            question=question,
            generation_config=generation_config,
            history=None,
        )
    if isinstance(response, tuple):
        response = response[0]
    return {
        "raw_text": str(response).strip(),
        "input_adaptation": {
            "mode": "official_sensenova_internvl_multi_image",
            "model_lifecycle": "process_persistent",
            "num_rgb_images": len(image_paths),
            "num_image_patches": sum(num_patches_list),
            "max_patches_per_image": max_per_image,
            "uses_depth": False,
            "uses_regions": False,
            "attention": "eager_v100_compatibility",
            "dtype": str(inference_dtype).removeprefix("torch."),
            "bf16_mode": bf16_mode,
            "device_map": device_map_mode(device_map),
            "dynamic_code_revision": code_revision,
        },
    }
