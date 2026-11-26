from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from .device import device_map_mode, inference_device_map, model_input_device


def build_geometry_inputs(images: list[Any], image_grid_thw: Any) -> list[Any]:
    """Match the official Qwen3.5 geometry-image resize and padding path."""
    import numpy as np
    import torch
    from PIL import Image

    tensors = []
    max_height = 0
    max_width = 0
    for image, grid in zip(images, image_grid_thw):
        _, grid_height, grid_width = [int(value) for value in grid.tolist()]
        target_height = grid_height * 14
        target_width = grid_width * 14
        resized = image.resize(
            (target_width, target_height),
            Image.Resampling.BICUBIC,
        )
        tensor = (
            torch.from_numpy(np.array(resized, copy=True))
            .permute(2, 0, 1)
            .float()
            / 255.0
        )
        tensors.append(tensor)
        max_height = max(max_height, target_height)
        max_width = max(max_width, target_width)

    padded = []
    for tensor in tensors:
        height_padding = max_height - tensor.shape[1]
        width_padding = max_width - tensor.shape[2]
        if height_padding or width_padding:
            top = height_padding // 2
            left = width_padding // 2
            tensor = torch.nn.functional.pad(
                tensor,
                (
                    left,
                    width_padding - left,
                    top,
                    height_padding - top,
                ),
                mode="constant",
                value=1.0,
            )
        padded.append(tensor)
    return padded


_SPATIALSTACK_RUNTIME_CACHE: dict[tuple[str, str, str, str], tuple[Any, ...]] = {}


def _load_spatialstack_runtime(
    model_path: Path,
    repo_path: Path,
    geometry_path: Path,
    device: str,
) -> tuple[Any, ...]:
    cache_key = (
        str(model_path.resolve()),
        str(repo_path.resolve()),
        str(geometry_path.resolve()),
        device,
    )
    cached = _SPATIALSTACK_RUNTIME_CACHE.get(cache_key)
    if cached is not None:
        return cached

    sys.path.insert(0, str(repo_path / "src"))
    import torch
    from qwen_vl.model.modeling_qwen3_5 import (
        Qwen3_5ForConditionalGenerationWithGeometry,
    )
    from transformers import AutoConfig, AutoProcessor, AutoTokenizer

    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    if not getattr(config, "use_geometry_encoder", False):
        raise RuntimeError(
            "SpatialStack checkpoint does not enable its geometry encoder"
        )
    config.geometry_encoder_path = str(geometry_path)
    device_map = inference_device_map(device)
    model = Qwen3_5ForConditionalGenerationWithGeometry.from_pretrained(
        model_path,
        config=config,
        geometry_encoder_path=str(geometry_path),
        dtype=torch.float16,
        device_map=device_map,
        attn_implementation="eager",
        local_files_only=True,
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        padding_side="left",
        local_files_only=True,
    )
    processor = AutoProcessor.from_pretrained(
        model_path,
        min_pixels=256 * 28 * 28,
        max_pixels=1_605_632,
        padding_side="left",
        local_files_only=True,
    )
    runtime = (
        config,
        model,
        tokenizer,
        processor,
        model_input_device(model, device),
        device_map,
    )
    _SPATIALSTACK_RUNTIME_CACHE[cache_key] = runtime
    return runtime

def run(
    *,
    model_path: Path,
    repo_path: Path | None,
    image_paths: list[Path],
    system_prompt: str,
    prompt: str,
    generation: dict[str, Any],
    device: str,
    geometry_model_path: str,
) -> dict[str, Any]:
    if repo_path is None or not repo_path.is_dir():
        raise FileNotFoundError(
            f"SpatialStack official repository is missing: {repo_path}"
        )
    if not model_path.is_dir():
        raise FileNotFoundError(
            f"SpatialStack model directory is missing: {model_path}"
        )
    geometry_path = Path(geometry_model_path)
    if not geometry_path.is_dir():
        raise FileNotFoundError(
            f"SpatialStack VGGT directory is missing: {geometry_path}"
        )
    import torch
    from PIL import Image

    config, model, tokenizer, processor, input_device, device_map = (
        _load_spatialstack_runtime(
            model_path, repo_path, geometry_path, device
        )
    )

    images = [Image.open(path).convert("RGB") for path in image_paths]
    content: list[dict[str, Any]] = []
    for index, image in enumerate(images, start=1):
        content.append({"type": "text", "text": f"View {index}:"})
        content.append({"type": "image", "image": image})
    content.append({"type": "text", "text": prompt})
    messages = [[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ]]
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = processor(
        text=text,
        images=images,
        videos=None,
        padding=True,
        return_tensors="pt",
    )
    geometry = build_geometry_inputs(images, inputs["image_grid_thw"])
    inputs["geometry_encoder_inputs"] = [
        torch.stack(geometry).to(input_device)
    ]
    inputs = inputs.to(input_device)
    input_length = int(inputs.input_ids.shape[-1])

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            do_sample=False,
            num_beams=int(generation.get("num_beams", 1)),
            max_new_tokens=int(generation.get("max_new_tokens", 1024)),
            use_cache=True,
        )
    raw_text = processor.batch_decode(
        output_ids[:, input_length:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()
    return {
        "raw_text": raw_text,
        "input_adaptation": {
            "mode": "official_spatialstack_qwen35_multi_image",
            "model_lifecycle": "process_persistent",
            "num_rgb_images": len(images),
            "uses_geometry_encoder": "VGGT-1B",
            "geometry_reference_frame": getattr(config, "reference_frame", None),
            "uses_depth": False,
            "uses_regions": False,
            "attention": "eager_v100_compatibility",
            "dtype": "float16",
            "device_map": device_map_mode(device_map),
        },
    }
