from __future__ import annotations

from pathlib import Path
from typing import Any

from .device import device_map_mode, inference_device_map, model_input_device


_HF_RUNTIME_CACHE: dict[tuple[Any, ...], tuple[Any, Any, Any, Any]] = {}


def _load_hf_runtime(
    *,
    model_path: Path,
    device: str,
    model_class_name: str,
    trust_remote_code: bool,
    processor_kwargs: dict[str, Any],
    attn_implementation: str,
    model_dtype: str,
) -> tuple[Any, Any, Any, Any]:
    import torch
    import transformers
    from transformers import AutoProcessor

    cache_key = (
        str(model_path.resolve()),
        device,
        model_class_name,
        trust_remote_code,
        tuple(sorted(processor_kwargs.items())),
        attn_implementation,
        model_dtype,
    )
    cached = _HF_RUNTIME_CACHE.get(cache_key)
    if cached is not None:
        return cached

    model_class = getattr(transformers, model_class_name)
    dtype = getattr(torch, model_dtype)
    processor = AutoProcessor.from_pretrained(
        model_path,
        trust_remote_code=trust_remote_code,
        local_files_only=True,
        **processor_kwargs,
    )
    device_map = inference_device_map(device)
    load_kwargs = {
        "device_map": device_map,
        "low_cpu_mem_usage": True,
        "trust_remote_code": trust_remote_code,
        "local_files_only": True,
        "attn_implementation": attn_implementation,
    }
    try:
        model = model_class.from_pretrained(model_path, dtype=dtype, **load_kwargs)
    except TypeError:
        model = model_class.from_pretrained(
            model_path, torch_dtype=dtype, **load_kwargs
        )
    model.eval()
    runtime = (processor, model, model_input_device(model, device), device_map)
    _HF_RUNTIME_CACHE[cache_key] = runtime
    return runtime

def run_hf_chat(
    *,
    model_path: Path,
    image_paths: list[Path],
    system_prompt: str,
    prompt: str,
    generation: dict[str, Any],
    device: str,
    model_class_name: str,
    trust_remote_code: bool = False,
    template_kwargs: dict[str, Any] | None = None,
    processor_kwargs: dict[str, Any] | None = None,
    attn_implementation: str = "eager",
    suppress_pad_token: bool = False,
    generation_overrides: dict[str, Any] | None = None,
    model_dtype: str = "float16",
) -> dict[str, Any]:
    if not model_path.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {model_path}")

    import torch
    from PIL import Image

    processor, model, input_device, device_map = _load_hf_runtime(
        model_path=model_path,
        device=device,
        model_class_name=model_class_name,
        trust_remote_code=trust_remote_code,
        processor_kwargs=processor_kwargs or {},
        attn_implementation=attn_implementation,
        model_dtype=model_dtype,
    )

    images = [Image.open(path).convert("RGB") for path in image_paths]
    content: list[dict[str, Any]] = []
    for index, image in enumerate(images, start=1):
        content.append({"type": "text", "text": f"View {index}:"})
        content.append({"type": "image", "image": image})
    content.append({"type": "text", "text": prompt})
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        **(template_kwargs or {}),
    )
    inputs = inputs.to(input_device)
    input_length = int(inputs["input_ids"].shape[-1])
    image_grid_thw = inputs.get("image_grid_thw")
    image_grid_thw = (
        image_grid_thw.detach().cpu().tolist()
        if image_grid_thw is not None
        else None
    )

    generate_kwargs: dict[str, Any] = {
        "do_sample": False,
        "num_beams": int(generation.get("num_beams", 1)),
        "max_new_tokens": int(generation.get("max_new_tokens", 1024)),
        "use_cache": True,
    }
    generate_kwargs.update(generation_overrides or {})
    if suppress_pad_token:
        suppress_tokens = list(model.generation_config.suppress_tokens or [])
        pad_token_id = processor.tokenizer.pad_token_id
        if pad_token_id is not None and pad_token_id not in suppress_tokens:
            suppress_tokens.append(pad_token_id)
        generate_kwargs["suppress_tokens"] = suppress_tokens
    with torch.inference_mode():
        generated = model.generate(**inputs, **generate_kwargs)
    includes_prompt = (
        generated.shape[-1] >= input_length
        and torch.equal(generated[:, :input_length], inputs["input_ids"])
    )
    response_ids = generated[:, input_length:] if includes_prompt else generated
    text = processor.batch_decode(
        response_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()
    raw_with_special_tokens = processor.batch_decode(
        response_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )[0].strip()
    return {
        "raw_text": text,
        "input_adaptation": {
            "mode": "native_multi_image_chat",
            "model_lifecycle": "process_persistent",
            "num_rgb_images": len(images),
            "uses_depth": False,
            "uses_regions": False,
            "attention": attn_implementation,
            "dtype": model_dtype,
            "device_map": device_map_mode(device_map),
            "processor_overrides": processor_kwargs or {},
            "generated_includes_prompt": includes_prompt,
            "input_token_count": input_length,
            "image_grid_thw": image_grid_thw,
            "generated_token_count": int(response_ids.shape[-1]),
            "empty_decode_special_tokens": (
                raw_with_special_tokens if not text else None
            ),
            "suppresses_pad_token": suppress_pad_token,
            "generation_overrides": generation_overrides or {},
        },
    }
