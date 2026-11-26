"""Load the official Orient-Anything V2 checkpoint for masked-object inference."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms as TF

from vision_tower import VGGT_OriAny_Ref


HF_REPO_ID = "Viglong/OriAnyV2_ckpt"
HF_CKPT_PATH = "demo_ckpts/rotmod_realrotaug_best.pt"
DEFAULT_LOCAL_FILENAMES = (
    "rotmod_realrotaug_best.pt",
    "demo_ckpts/rotmod_realrotaug_best.pt",
)


def build_predictor(model_path: str, device: str | None = None):
    return OrientAnythingV2Predictor(model_path=model_path, device=device)


class OrientAnythingV2Predictor:
    def __init__(self, model_path: str, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cuda" and torch.cuda.is_available():
            major = torch.cuda.get_device_capability(self.device)[0]
            self.dtype = torch.bfloat16 if major >= 8 else torch.float16
        else:
            self.dtype = torch.float32
        self.model = VGGT_OriAny_Ref(out_dim=900, dtype=self.dtype, nopretrain=True)
        ckpt_path = _resolve_checkpoint(model_path)
        try:
            checkpoint = torch.load(str(ckpt_path), map_location="cpu", mmap=True)
        except TypeError:
            checkpoint = torch.load(str(ckpt_path), map_location="cpu")
        state = (
            checkpoint.get("state_dict", checkpoint.get("model", checkpoint))
            if isinstance(checkpoint, dict)
            else checkpoint
        )
        self.model.load_state_dict(state, strict=True)
        del state, checkpoint
        gc.collect()
        self.model.eval()
        self.model.to(self.device)

    @torch.no_grad()
    def predict(self, crop_path: str, mask_path: str | None = None, **_: Any) -> dict[str, Any]:
        image = Image.open(crop_path).convert("RGB")
        if mask_path:
            image = _apply_mask_to_white_background(image=image, mask_path=mask_path)
        tensor = _preprocess_images([image], mode="pad").to(self.device)
        pose_enc = self.model(tensor.unsqueeze(0)).view(1, -1)
        az, el, rot, alpha = _decode_pose(pose_enc)
        rotation_matrix = _azi_ele_rot_to_matrix(az, el, rot).squeeze(0).cpu().numpy()
        # The official angles are decoded into an object-to-camera rotation matrix.
        # The estimator maps the local front axis through this rotation.
        confidence = 1.0 if alpha > 0 else 0.5
        return {
            "rotation_matrix": rotation_matrix.tolist(),
            "confidence": float(confidence),
            "azimuth": float(az),
            "elevation": float(el),
            "rotation": float(rot),
            "alpha": int(alpha),
        }


def _resolve_checkpoint(model_path: str) -> Path:
    root = Path(model_path).expanduser()
    if root.is_file():
        return root
    if root.is_dir():
        for name in DEFAULT_LOCAL_FILENAMES:
            candidate = root / name
            if candidate.is_file():
                return candidate
        matches = sorted(root.rglob("*.pt"))
        if matches:
            return matches[0]
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise FileNotFoundError(
            f"Orient-Anything-V2 checkpoint not found under {model_path}. "
            "Install huggingface_hub or download rotmod_realrotaug_best.pt locally."
        ) from exc
    return Path(
        hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=HF_CKPT_PATH,
            repo_type="model",
            cache_dir=str(root) if root.suffix == "" else None,
            resume_download=True,
        )
    )


def _apply_mask_to_white_background(image: Image.Image, mask_path: str) -> Image.Image:
    mask = Image.open(mask_path).convert("L")
    if mask.size != image.size:
        mask = mask.resize(image.size, Image.Resampling.NEAREST)
    image_np = np.asarray(image, dtype=np.uint8)
    mask_np = np.asarray(mask, dtype=np.uint8) > 0
    out = np.full_like(image_np, 255)
    out[mask_np] = image_np[mask_np]
    return Image.fromarray(out, mode="RGB")


def _preprocess_images(image_list: list[Image.Image], mode: str = "pad", target_size: int = 518) -> torch.Tensor:
    to_tensor = TF.ToTensor()
    images = []
    shapes = set()
    for image in image_list:
        width, height = image.size
        if mode == "pad":
            scale = target_size / max(width, height)
            new_width = max(14, round(width * scale / 14) * 14)
            new_height = max(14, round(height * scale / 14) * 14)
        elif mode == "crop":
            new_width = target_size
            new_height = round(height * (new_width / width) / 14) * 14
        else:
            raise ValueError(f"Unsupported preprocess mode: {mode}")
        img = image.resize((new_width, new_height), Image.Resampling.BICUBIC)
        tensor = to_tensor(img)
        if mode == "crop" and new_height > target_size:
            start_y = (new_height - target_size) // 2
            tensor = tensor[:, start_y:start_y + target_size, :]
        if mode == "pad":
            h_padding = target_size - tensor.shape[1]
            w_padding = target_size - tensor.shape[2]
            if h_padding > 0 or w_padding > 0:
                pad_top = h_padding // 2
                pad_bottom = h_padding - pad_top
                pad_left = w_padding // 2
                pad_right = w_padding - pad_left
                tensor = F.pad(tensor, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=1.0)
        shapes.add((tensor.shape[1], tensor.shape[2]))
        images.append(tensor)
    if len(shapes) > 1:
        max_height = max(shape[0] for shape in shapes)
        max_width = max(shape[1] for shape in shapes)
        padded = []
        for tensor in images:
            h_padding = max_height - tensor.shape[1]
            w_padding = max_width - tensor.shape[2]
            pad_top = h_padding // 2
            pad_bottom = h_padding - pad_top
            pad_left = w_padding // 2
            pad_right = w_padding - pad_left
            padded.append(F.pad(tensor, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=1.0))
        images = padded
    return torch.stack(images)


def _decode_pose(pose_enc: torch.Tensor) -> tuple[float, float, float, int]:
    angle_az = torch.argmax(pose_enc[:, 0:360], dim=-1)
    angle_el = torch.argmax(pose_enc[:, 360:540], dim=-1) - 90
    angle_ro = torch.argmax(pose_enc[:, 540:900], dim=-1) - 180
    distribute = torch.sigmoid(pose_enc[:, 0:360]).detach().cpu().float().numpy()
    alpha = _estimate_alpha(distribute[0])
    return float(angle_az[0]), float(angle_el[0]), float(angle_ro[0]), int(alpha)


def _estimate_alpha(distribution: np.ndarray) -> int:
    # Lightweight confidence proxy compatible with the official alpha semantics:
    # alpha=0 means weak/non-directional; positive values mean directional.
    distribution = np.asarray(distribution, dtype=float)
    contrast = float(distribution.max() - distribution.mean())
    return 1 if contrast >= 0.05 else 0


def _axis_angle_rotation(axis: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    axis = torch.as_tensor(axis).float()
    theta = torch.as_tensor(theta).float()
    if axis.ndim == 1:
        axis = axis.unsqueeze(0)
    if theta.ndim == 0:
        theta = theta.unsqueeze(0)
    axis = axis / torch.norm(axis, dim=1, keepdim=True)
    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)
    one_minus_cos = 1 - cos_t
    rot = torch.zeros((axis.shape[0], 3, 3), dtype=axis.dtype, device=axis.device)
    rot[:, 0, 0] = cos_t + x * x * one_minus_cos
    rot[:, 0, 1] = x * y * one_minus_cos - z * sin_t
    rot[:, 0, 2] = x * z * one_minus_cos + y * sin_t
    rot[:, 1, 0] = y * x * one_minus_cos + z * sin_t
    rot[:, 1, 1] = cos_t + y * y * one_minus_cos
    rot[:, 1, 2] = y * z * one_minus_cos - x * sin_t
    rot[:, 2, 0] = z * x * one_minus_cos - y * sin_t
    rot[:, 2, 1] = z * y * one_minus_cos + x * sin_t
    rot[:, 2, 2] = cos_t + z * z * one_minus_cos
    return rot


def _azi_ele_rot_to_matrix(azi: float, ele: float, rot: float) -> torch.Tensor:
    azi_t = torch.as_tensor(azi).float() * torch.pi / 180.0
    ele_t = torch.as_tensor(ele).float() * torch.pi / 180.0
    rot_t = torch.as_tensor(rot).float() * torch.pi / 180.0
    z_axis = torch.tensor([0.0, 0.0, 1.0])
    y_axis = torch.tensor([0.0, 1.0, 0.0])
    x_axis = torch.tensor([1.0, 0.0, 0.0])
    r_azi = _axis_angle_rotation(z_axis, -azi_t)
    r_ele = _axis_angle_rotation(y_axis, ele_t)
    r_rot = _axis_angle_rotation(x_axis, rot_t)
    return r_rot @ r_ele @ r_azi
