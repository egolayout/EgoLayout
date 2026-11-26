from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from .device import device_map_mode, inference_device_map, model_input_device


def build_multiview_video_prompt(
    image_token: str,
    image_count: int,
    system_prompt: str,
    prompt: str,
) -> str:
    if image_count < 1:
        raise ValueError("Cambrian-S requires at least one image")
    view_order = ", ".join(
        f"frame {index} is View {index}"
        for index in range(1, image_count + 1)
    )
    return (
        f"{image_token}\n"
        f"The visual input is one ordered {image_count}-frame sequence: "
        f"{view_order}.\n"
        f"{system_prompt}\n\n{prompt}"
    )


def prepare_multiview_video(
    images: list[Any],
    image_processors: list[Any],
    expand2square: Any,
) -> tuple[list[Any], list[tuple[int, int, int]]]:
    """Package ordered views like Cambrian's official process_videos output."""

    if not images:
        raise ValueError("Cambrian-S requires at least one image")
    frame_size = images[0].size
    if any(image.size != frame_size for image in images[1:]):
        raise ValueError(
            "Cambrian-S MIV input requires all views to have the same resolution; "
            f"got {[image.size for image in images]}"
        )

    video_aux_list = []
    for processor in image_processors:
        background = tuple(int(value * 255) for value in processor.image_mean)
        padded_frames = [
            expand2square(image, background)
            for image in images
        ]
        pixels = processor.preprocess(
            padded_frames,
            return_tensors="pt",
        )["pixel_values"]
        video_aux_list.append(pixels.unsqueeze(0).half())

    width, height = frame_size
    return video_aux_list, [(width, height, len(images))]


def enable_embedded_siglip_checkpoint(config: Any) -> Any:
    """Delay SigLIP creation until outside Transformers' meta-device context."""
    towers = list(getattr(config, "mm_vision_tower_aux_list", []))
    if towers != ["google/siglip2-so400m-patch14-384"]:
        raise RuntimeError(f"Unsupported Cambrian-S vision towers: {towers}")
    config.unfreeze_mm_vision_tower = False
    return config


def _load_embedded_siglip_weights(vision_tower: Any, model_path: Path) -> int:
    from safetensors import safe_open

    index_path = model_path / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(
            f"Cambrian-S checkpoint index is missing: {index_path}"
        )
    weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    prefix = "model.vision_tower_aux_list.0.vision_tower."
    expected = set(vision_tower.state_dict())
    shard_keys: dict[str, list[tuple[str, str]]] = {}
    for full_key, shard_name in weight_map.items():
        if not full_key.startswith(prefix):
            continue
        local_key = full_key.removeprefix(prefix)
        if local_key in expected:
            shard_keys.setdefault(shard_name, []).append((full_key, local_key))

    loaded: set[str] = set()
    for shard_name, entries in sorted(shard_keys.items()):
        shard_path = model_path / shard_name
        with safe_open(shard_path, framework="pt", device="cpu") as handle:
            state_dict = {
                local_key: handle.get_tensor(full_key)
                for full_key, local_key in entries
            }
        vision_tower.load_state_dict(state_dict, strict=False)
        loaded.update(state_dict)

    missing = sorted(expected - loaded)
    if missing:
        preview = ", ".join(missing[:5])
        raise RuntimeError(
            f"Cambrian-S embedded SigLIP is missing {len(missing)} weights: {preview}"
        )
    return len(loaded)


def install_embedded_siglip_loader(model_path: Path) -> None:
    import torch.nn as nn
    from cambrian.model.multimodal_encoder import llava_next_siglip_encoder

    tower_class = llava_next_siglip_encoder.SigLipVisionTower
    if getattr(tower_class, "_open_weight_embedded_loader", False):
        return

    def load_model_from_parent_checkpoint(self: Any, device_map: Any = None) -> None:
        del device_map
        if self.is_loaded:
            return
        self.vision_tower = llava_next_siglip_encoder.SigLipVisionModel(self.config)
        del self.vision_tower.vision_model.encoder.layers[-1:]
        self.vision_tower.vision_model.head = nn.Identity()
        self._open_weight_loaded_keys = _load_embedded_siglip_weights(
            self.vision_tower,
            model_path,
        )
        self.vision_tower.requires_grad_(False)
        self.is_loaded = True

    tower_class.load_model = load_model_from_parent_checkpoint
    tower_class._open_weight_embedded_loader = True


def align_multimodal_parameters(model: Any) -> str:
    """Co-locate Cambrian's visual path with token embeddings for concatenation."""
    import torch

    inner_model = model.get_model()
    target_device = model.get_input_embeddings().weight.device
    projector_device = next(inner_model.mm_projector.parameters()).device
    for vision_tower in model.get_vision_tower_aux_list():
        vision_tower.to(device=projector_device, dtype=torch.float16)
    if projector_device != target_device:
        inner_model.mm_projector.register_forward_hook(
            lambda _module, _inputs, output: output.to(target_device)
        )
    image_newline = inner_model.image_newline
    if image_newline.device != target_device:
        inner_model.image_newline = torch.nn.Parameter(
            image_newline.detach().to(target_device),
            requires_grad=image_newline.requires_grad,
        )
    return str(target_device)


_CAMBRIAN_RUNTIME_CACHE: dict[tuple[str, str, str], tuple[Any, ...]] = {}


def _load_cambrian_runtime(
    model_path: Path, repo_path: Path, device: str
) -> tuple[Any, ...]:
    cache_key = (str(model_path.resolve()), str(repo_path.resolve()), device)
    cached = _CAMBRIAN_RUNTIME_CACHE.get(cache_key)
    if cached is not None:
        return cached

    sys.path.insert(0, str(repo_path))
    from transformers import AutoConfig

    install_embedded_siglip_loader(model_path)
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    enable_embedded_siglip_checkpoint(config)

    from cambrian.mm_utils import get_model_name_from_path
    from cambrian.model.builder import load_pretrained_model

    device_map = inference_device_map(device)
    tokenizer, model, image_processor, _ = load_pretrained_model(
        str(model_path),
        None,
        get_model_name_from_path(str(model_path)),
        device_map=device_map,
        device="cuda" if device.startswith("cuda") else device,
        config=config,
        local_files_only=True,
    )
    multimodal_device = align_multimodal_parameters(model)
    runtime = (
        tokenizer,
        model,
        image_processor,
        model_input_device(model, device),
        device_map,
        multimodal_device,
    )
    _CAMBRIAN_RUNTIME_CACHE[cache_key] = runtime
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
) -> dict[str, Any]:
    if repo_path is None or not repo_path.is_dir():
        raise FileNotFoundError(
            f"Cambrian-S official repository is missing: {repo_path}"
        )
    if not model_path.is_dir():
        raise FileNotFoundError(
            f"Cambrian-S model directory is missing: {model_path}"
        )
    if not image_paths:
        raise ValueError("Cambrian-S requires at least one image")
    (
        tokenizer,
        model,
        image_processor,
        input_device,
        device_map,
        multimodal_device,
    ) = _load_cambrian_runtime(model_path, repo_path, device)

    import torch
    from PIL import Image
    from cambrian.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
    from cambrian.conversation import conv_templates
    from cambrian.mm_utils import expand2square, tokenizer_image_token
    images = [Image.open(path).convert("RGB") for path in image_paths]
    image_tensors, image_sizes = prepare_multiview_video(
        images,
        image_processor,
        expand2square,
    )
    image_tensors = [
        item.to(device=input_device, dtype=torch.float16)
        for item in image_tensors
    ]

    question = build_multiview_video_prompt(
        DEFAULT_IMAGE_TOKEN,
        len(images),
        system_prompt,
        prompt,
    )
    conversation = conv_templates["qwen_2"].copy()
    conversation.append_message(conversation.roles[0], question)
    conversation.append_message(conversation.roles[1], None)
    full_prompt = conversation.get_prompt()
    input_ids = tokenizer_image_token(
        full_prompt,
        tokenizer,
        IMAGE_TOKEN_INDEX,
        return_tensors="pt",
    ).unsqueeze(0).to(input_device)

    with torch.inference_mode():
        output_ids = model.generate(
            inputs=input_ids,
            images=image_tensors,
            image_sizes=image_sizes,
            use_cache=True,
            do_sample=False,
            num_beams=int(generation.get("num_beams", 1)),
            max_new_tokens=int(generation.get("max_new_tokens", 1024)),
        )
    raw_text = tokenizer.batch_decode(
        output_ids,
        skip_special_tokens=True,
    )[0].strip()
    return {
        "raw_text": raw_text,
        "input_adaptation": {
            "mode": "official_cambrian_s_multiview_video_miv",
            "model_lifecycle": "process_persistent",
            "num_rgb_images": len(images),
            "visual_token_count": 1,
            "image_size_metadata": list(image_sizes[0]),
            "uses_embedded_siglip2": True,
            "embedded_siglip_weight_count": getattr(
                model.get_vision_tower_aux_list()[0],
                "_open_weight_loaded_keys",
                None,
            ),
            "multimodal_device": multimodal_device,
            "uses_depth": False,
            "uses_regions": False,
            "attention": "eager_v100_compatibility",
            "dtype": "float16",
            "device_map": device_map_mode(device_map),
        },
    }
