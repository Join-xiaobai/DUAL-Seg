"""
Leak-Free 3D Gaussian-Weighted Sliding-Window Full-Volume Inference for DUAL-Seg.

Produces full-volume predictions without any ground-truth bounding box cropping:
- `seg_logits` & `seg_probs`: (C, D, H, W)
- `u_a_logits` & `u_a_map`: (D, H, W)
- `u_d_logits` & `u_d_map`: (D, H, W)
- `u_d_case_logits` & `u_d_case`: scalar case-level domain shift score
"""

from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from torch.amp import autocast


def _build_gaussian_weight(patch_size: Tuple[int, int, int], sigma_scale: float = 0.125) -> torch.Tensor:
    """Builds a smooth 3D Gaussian importance map to suppress patch-boundary seam artifacts."""
    grids = []
    for sz in patch_size:
        coords = torch.linspace(-1.0, 1.0, steps=sz, dtype=torch.float32)
        sigma = max(sigma_scale * 2.0, 1e-3)
        g = torch.exp(-0.5 * (coords / sigma) ** 2)
        grids.append(g)
    w = grids[0][:, None, None] * grids[1][None, :, None] * grids[2][None, None, :]
    w = w / w.max().clamp(min=1e-6)
    return w.clamp(min=1e-3)


def _compute_steps(vol_size: int, patch_size: int, overlap: float) -> List[int]:
    if vol_size <= patch_size:
        return [0]
    stride = max(1, int(round(patch_size * (1.0 - overlap))))
    steps = list(range(0, vol_size - patch_size + 1, stride))
    if steps[-1] != vol_size - patch_size:
        steps.append(vol_size - patch_size)
    return steps


@torch.no_grad()
def sliding_window_inference_3d(
    model: torch.nn.Module,
    volume: torch.Tensor,
    patch_size: Tuple[int, int, int] = (64, 128, 128),
    overlap: float = 0.5,
    sw_batch_size: int = 4,
    device: torch.device = torch.device("cuda"),
    use_amp: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    Runs 3D Gaussian-weighted sliding-window inference on a single full volume.

    Args:
        model: DUALSeg (in eval mode).
        volume: Tensor of shape (1, D, H, W) or (1, 1, D, H, W) on CPU or GPU.
        patch_size: (pd, ph, pw).
        overlap: Fractional overlap in [0, 0.75].
        sw_batch_size: Number of 3D patches evaluated per GPU forward pass.
        device: Target compute device.
        use_amp: Enable mixed precision on CUDA.

    Returns:
        Dict of CPU float32 tensors with original spatial shape (D, H, W).
    """
    if volume.ndim == 4:
        vol = volume.unsqueeze(0)  # (1, 1, D, H, W)
    elif volume.ndim == 5:
        vol = volume
    else:
        raise ValueError(f"Expected 4D or 5D volume tensor, got shape {tuple(volume.shape)}")

    _, _, D, H, W = vol.shape
    pd, ph, pw = patch_size
    pad_d = max(0, pd - D)
    pad_h = max(0, ph - H)
    pad_w = max(0, pw - W)
    if pad_d > 0 or pad_h > 0 or pad_w > 0:
        vol = F.pad(vol, (0, pad_w, 0, pad_h, 0, pad_d), mode="constant", value=0.0)

    _, _, pD, pH, pW = vol.shape
    z_steps = _compute_steps(pD, pd, overlap)
    y_steps = _compute_steps(pH, ph, overlap)
    x_steps = _compute_steps(pW, pw, overlap)

    coords = [(z, y, x) for z in z_steps for y in y_steps for x in x_steps]
    num_classes = getattr(model, "num_classes", 4)

    # Accumulate on CPU float32 (keeps GPU VRAM flat regardless of volume size!)
    seg_acc = torch.zeros((num_classes, pD, pH, pW), dtype=torch.float32)
    ua_acc = torch.zeros((pD, pH, pW), dtype=torch.float32)
    ud_acc = torch.zeros((pD, pH, pW), dtype=torch.float32)
    weight_acc = torch.zeros((pD, pH, pW), dtype=torch.float32)

    gauss_w = _build_gaussian_weight(patch_size)
    case_logits_list: List[float] = []

    for start in range(0, len(coords), sw_batch_size):
        batch_coords = coords[start : start + sw_batch_size]
        patches = torch.cat(
            [vol[:, :, z : z + pd, y : y + ph, x : x + pw] for (z, y, x) in batch_coords],
            dim=0,
        ).to(device, non_blocking=True)

        with autocast(device_type="cuda", enabled=(use_amp and device.type == "cuda")):
            out = model(patches, update_domain_stats=False, no_grad_backbone=True)

        seg_b = out["seg_logits"].float().cpu()
        ua_b = out["u_a_logits"].float().cpu()[:, 0]
        ud_b = out["u_d_logits"].float().cpu()[:, 0]
        if "u_d_case_logits" in out:
            case_logits_list.extend(out["u_d_case_logits"].float().cpu().reshape(-1).tolist())

        for i, (z, y, x) in enumerate(batch_coords):
            seg_acc[:, z : z + pd, y : y + ph, x : x + pw] += seg_b[i] * gauss_w
            ua_acc[z : z + pd, y : y + ph, x : x + pw] += ua_b[i] * gauss_w
            ud_acc[z : z + pd, y : y + ph, x : x + pw] += ud_b[i] * gauss_w
            weight_acc[z : z + pd, y : y + ph, x : x + pw] += gauss_w

    weight_safe = weight_acc.clamp(min=1e-6)
    seg_logits = (seg_acc / weight_safe.unsqueeze(0))[:, :D, :H, :W].contiguous()
    ua_logits = (ua_acc / weight_safe)[:D, :H, :W].contiguous()
    ud_logits = (ud_acc / weight_safe)[:D, :H, :W].contiguous()

    seg_probs = F.softmax(seg_logits, dim=0)
    ua_map = torch.sigmoid(ua_logits)
    ud_map = torch.sigmoid(ud_logits)

    # Case-level U_D aggregation: average of top-25% windows (sensitive to localized artifacts
    # as well as global shifts, without over-triggering on a single edge patch)
    if case_logits_list:
        arr = np.sort(np.asarray(case_logits_list, dtype=np.float64))
        top_k = max(1, int(np.ceil(0.25 * len(arr))))
        case_logit_val = float(arr[-top_k:].mean())
        case_logit_mean = float(arr.mean())
    else:
        case_logit_val = float(ud_logits.mean().item())
        case_logit_mean = case_logit_val

    return {
        "seg_logits": seg_logits,
        "seg_probs": seg_probs,
        "u_a_logits": ua_logits,
        "u_a_map": ua_map,
        "u_d_logits": ud_logits,
        "u_d_map": ud_map,
        "u_d_case_logits": torch.tensor(case_logit_val, dtype=torch.float32),
        "u_d_case_logits_mean": torch.tensor(case_logit_mean, dtype=torch.float32),
        "u_d_case": torch.sigmoid(torch.tensor(case_logit_val, dtype=torch.float32)),
        "num_windows": len(coords),
    }
