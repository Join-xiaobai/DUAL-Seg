"""
Standardized GPU Peak Memory (VRAM) and Synchronized Inference Latency Profiler.

Measures single-patch and full-volume 3D sliding-window throughput and peak GPU memory
allocation/reservation on CUDA devices under PyTorch AMP FP16 with explicit warm-up
and CUDA synchronization.
"""

import argparse
import json
import time
import yaml
import torch

from src.calibration.gate4_evaluation import _load_model_from_ckpt
from src.datasets.curvas_dataset import CURVASFullVolumeDataset
from src.utils.sliding_window import sliding_window_inference_3d


@torch.no_grad()
def profile_model(
    ckpt_path: str,
    config_path: str,
    warmup_iters: int = 3,
    timed_iters: int = 10,
    sw_batch_size: int = 2,
    num_volumes: int = 3,
    out_json: str = None,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    patch_size = tuple(data_cfg.get("patch_size", [64, 128, 128]))
    sw_overlap = float(data_cfg.get("sw_overlap", 0.5))
    roi_dir = data_cfg.get("roi_dir")
    val_cases = data_cfg.get("val_cases", [])[:num_volumes]

    model = _load_model_from_ckpt(ckpt_path, device)
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())

    dummy = torch.randn((sw_batch_size, 1, *patch_size), device=device, dtype=torch.float32)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    for _ in range(warmup_iters):
        with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
            _ = model(dummy, update_domain_stats=False, no_grad_backbone=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    patch_latencies = []
    for _ in range(timed_iters):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
            _ = model(dummy, update_domain_stats=False, no_grad_backbone=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        patch_latencies.append(time.perf_counter() - t0)

    patch_peak_alloc_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    )
    patch_peak_resv_mb = (
        torch.cuda.max_memory_reserved(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    )

    vol_records = []
    if roi_dir and val_cases:
        ds = CURVASFullVolumeDataset(roi_dir=roi_dir, cases=val_cases, cache_in_ram=False)
        for idx in range(len(ds)):
            item = ds[idx]
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            out = sliding_window_inference_3d(
                model,
                item["image"],
                patch_size=patch_size,
                overlap=sw_overlap,
                sw_batch_size=sw_batch_size,
                device=device,
                use_amp=(device.type == "cuda"),
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
            vol_records.append(
                {
                    "case_id": item["case_id"],
                    "shape_zyx": list(item["image"].shape[1:]),
                    "num_windows": int(out["num_windows"]),
                    "inference_s": round(dt, 4),
                    "peak_vram_allocated_mb": round(
                        torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2
                    )
                    if device.type == "cuda"
                    else 0.0,
                    "peak_vram_reserved_mb": round(
                        torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2
                    )
                    if device.type == "cuda"
                    else 0.0,
                }
            )

    summary = {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "cuda_version": torch.version.cuda,
        "pytorch_version": torch.__version__,
        "total_params": total_params,
        "patch_size": list(patch_size),
        "sw_batch_size": sw_batch_size,
        "sw_overlap": sw_overlap,
        "amp_fp16": device.type == "cuda",
        "patch_mean_latency_ms": round(1000.0 * sum(patch_latencies) / len(patch_latencies), 3),
        "patch_peak_vram_allocated_mb": round(patch_peak_alloc_mb, 2),
        "patch_peak_vram_reserved_mb": round(patch_peak_resv_mb, 2),
        "volume_profiles": vol_records,
    }

    if out_json:
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Profile GPU VRAM and synchronized inference latency")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--warmup_iters", type=int, default=3)
    parser.add_argument("--timed_iters", type=int, default=10)
    parser.add_argument("--sw_batch_size", type=int, default=2)
    parser.add_argument("--num_volumes", type=int, default=3)
    parser.add_argument("--out_json", default=None)
    args = parser.parse_args()
    profile_model(
        ckpt_path=args.ckpt,
        config_path=args.config,
        warmup_iters=args.warmup_iters,
        timed_iters=args.timed_iters,
        sw_batch_size=args.sw_batch_size,
        num_volumes=args.num_volumes,
        out_json=args.out_json,
    )
