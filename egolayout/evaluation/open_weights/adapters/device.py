from __future__ import annotations

from typing import Any


def inference_device_map(device: str) -> str | dict[str, str]:
    """Balance model weights whenever more than one CUDA device is visible."""
    import torch

    if device.startswith("cuda") and torch.cuda.device_count() > 1:
        return "balanced"
    return {"": device}


def model_input_device(model: Any, fallback: str) -> str:
    """Return the device holding token embeddings for sharded generation."""
    try:
        embedding_device = model.get_input_embeddings().weight.device
        if embedding_device.type != "meta":
            return str(embedding_device)
    except (AttributeError, RuntimeError, TypeError):
        pass
    return fallback


def device_map_mode(device_map: str | dict[str, str]) -> str:
    return device_map if isinstance(device_map, str) else "single_device"
