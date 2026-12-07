"""
Unified Rigorous Training Pipeline for DUAL-Seg Benchmark (v1 legacy & v2 disentangled).
Features:
- Deterministic validation evaluation (no random-crop variance across epochs)
- Foreground-balanced training patch sampling with intensity-preserving flips
- Multi-view global & spatially localized domain perturbations for v2 U_D disentanglement
- Live clean-vs-shifted uncertainty diagnostics logged per epoch
- Cosine Annealing LR, AMP, Early Stopping, and Best-Checkpoint Saving
"""

import os
import argparse
import yaml
import json
import time
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.models.dual_seg import DUALSeg
from src.datasets.curvas_dataset import CURVASDataset, CURVASFullVolumeDataset
from src.losses.disentangled_loss import DUALSegLoss
from src.metrics.evaluation import (
    compute_dice_score,
    compute_multi_rater_dice,
    compute_surface_metrics,
    compute_ged,
    compute_ece,
    compute_brier_score,
)
from src.utils.sliding_window import sliding_window_inference_3d


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def _apply_3d_blur(x: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    pad = kernel_size // 2
    return F.avg_pool3d(x, kernel_size=kernel_size, stride=1, padding=pad)


def generate_training_domain_shift(images: torch.Tensor):
    """
    Generates clinically plausible CT domain/acquisition perturbations for training U_D.
    Uses 4 training shift families (noise, gamma, affine HU drift, isotropic blur),
    deliberately reserving Rician noise, sinusoidal bias fields, and anisotropic z-blur
    as UNSEEN test-time shifts in Gate 4.
    Half of samples are globally shifted; half are spatially localized with soft 3D masks.
    """
    B, C, D, H, W = images.shape
    device = images.device
    perturbed = images.clone()
    shift_mask = torch.zeros((B, 1, D, H, W), device=device, dtype=images.dtype)
    shift_case_target = torch.zeros((B, 1), device=device, dtype=images.dtype)

    for b in range(B):
        img = images[b : b + 1]
        mode = np.random.choice(["gaussian_noise", "gamma_contrast", "intensity_affine", "gaussian_blur"])

        if mode == "gaussian_noise":
            sigma = float(np.random.uniform(0.05, 0.16))
            p_img = torch.clamp(img + torch.randn_like(img) * sigma, 0.0, 1.0)
        elif mode == "gamma_contrast":
            gamma = float(np.random.choice([np.random.uniform(0.50, 0.80), np.random.uniform(1.25, 1.80)]))
            p_img = torch.clamp(img.clamp(min=1e-5) ** gamma, 0.0, 1.0)
        elif mode == "intensity_affine":
            scale = float(np.random.choice([np.random.uniform(0.68, 0.85), np.random.uniform(1.15, 1.38)]))
            bias = float(np.random.uniform(-0.10, 0.10))
            p_img = torch.clamp(img * scale + bias, 0.0, 1.0)
        else:
            k = int(np.random.choice([3, 5]))
            p_img = _apply_3d_blur(img, kernel_size=k)

        # 50% global shift, 50% spatially localized 3D shift
        if np.random.rand() < 0.5:
            m = torch.ones((1, 1, D, H, W), device=device, dtype=images.dtype)
            case_t = 1.0
        else:
            m = torch.zeros((1, 1, D, H, W), device=device, dtype=images.dtype)
            sd = int(np.random.randint(max(6, D // 3), max(7, int(D * 0.75))))
            sh = int(np.random.randint(max(24, H // 3), max(25, int(H * 0.75))))
            sw = int(np.random.randint(max(24, W // 3), max(25, int(W * 0.75))))
            z0 = int(np.random.randint(0, max(1, D - sd + 1)))
            y0 = int(np.random.randint(0, max(1, H - sh + 1)))
            x0 = int(np.random.randint(0, max(1, W - sw + 1)))
            m[:, :, z0 : z0 + sd, y0 : y0 + sh, x0 : x0 + sw] = 1.0
            m = F.avg_pool3d(m, kernel_size=5, stride=1, padding=2)
            p_img = img * (1.0 - m) + p_img * m
            case_t = float(np.clip(m.mean().item() * 2.0, 0.5, 1.0))

        perturbed[b : b + 1] = p_img
        shift_mask[b : b + 1] = m
        shift_case_target[b, 0] = case_t

    return perturbed, shift_mask, shift_case_target


def train_one_epoch(
    model,
    loader,
    optimizer,
    scaler,
    criterion,
    device,
    grad_accum_steps=2,
    disentangle_mode="v2",
    detach_uncertainty_heads=True,
    run_perturbed_pass=True,
):
    model.train()
    total_loss = 0.0
    seg_loss = 0.0
    ua_loss = 0.0
    ud_loss = 0.0
    ud_case_loss = 0.0
    optimizer.zero_grad()

    for step, batch in enumerate(loader):
        images = batch["image"].to(device, non_blocking=True)
        soft_labels = batch["soft_label"].to(device, non_blocking=True)
        rater_entropy = batch["rater_entropy"].to(device, non_blocking=True)

        batch_device = {
            "soft_label": soft_labels,
            "rater_entropy": rater_entropy,
        }

        perturb_images = None
        shift_mask = None
        shift_case_target = None
        if run_perturbed_pass:
            if disentangle_mode == "v2":
                perturb_images, shift_mask, shift_case_target = generate_training_domain_shift(images)
            else:
                perturb_mode = np.random.choice(["noise", "gamma", "scale"])
                if perturb_mode == "noise":
                    perturb_images = torch.clamp(images + torch.randn_like(images) * 0.10, 0.0, 1.0)
                elif perturb_mode == "gamma":
                    perturb_images = torch.clamp(images.clamp(min=1e-5) ** (0.7 + 0.6 * np.random.rand()), 0.0, 1.0)
                else:
                    perturb_images = torch.clamp(images * (0.8 + 0.4 * np.random.rand()), 0.0, 1.0)

        with autocast(device_type="cuda", enabled=(device.type == "cuda")):
            outputs = model(images, update_domain_stats=(disentangle_mode == "v2"))
            perturb_outputs = None
            if run_perturbed_pass and perturb_images is not None:
                perturb_outputs = model(
                    perturb_images,
                    update_domain_stats=False,
                    no_grad_backbone=(disentangle_mode == "v2" and detach_uncertainty_heads),
                )
            losses = criterion(
                outputs,
                batch_device,
                perturb_outputs=perturb_outputs,
                shift_mask=shift_mask,
                shift_case_target=shift_case_target,
            )
            loss_tot = losses["loss_total"]
            # Optional multi-scale deep supervision (v3) on dec1 (1/2) & dec2 (1/4)
            if "ds_logits_1" in outputs and "ds_logits_2" in outputs:
                ds1_t = F.interpolate(soft_labels, size=outputs["ds_logits_1"].shape[2:], mode="trilinear", align_corners=False)
                ds2_t = F.interpolate(soft_labels, size=outputs["ds_logits_2"].shape[2:], mode="trilinear", align_corners=False)
                ds1_p = F.softmax(outputs["ds_logits_1"], dim=1)
                ds2_p = F.softmax(outputs["ds_logits_2"], dim=1)
                l_ds1 = criterion.ce_loss(outputs["ds_logits_1"], ds1_t) + criterion.dice_loss(ds1_p, ds1_t)
                l_ds2 = criterion.ce_loss(outputs["ds_logits_2"], ds2_t) + criterion.dice_loss(ds2_p, ds2_t)
                loss_tot = loss_tot + 0.30 * l_ds1 + 0.15 * l_ds2
            loss = loss_tot / grad_accum_steps

        scaler.scale(loss).backward()

        if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(loader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        total_loss += losses["loss_total"].item()
        seg_loss += losses["loss_seg"].item()
        ua_loss += losses["loss_a"].item()
        ud_loss += losses["loss_d"].item()
        ud_case_loss += losses.get("loss_d_case", torch.tensor(0.0)).item()

    num_steps = max(len(loader), 1)
    return {
        "train_loss": total_loss / num_steps,
        "train_seg_loss": seg_loss / num_steps,
        "train_ua_loss": ua_loss / num_steps,
        "train_ud_loss": ud_loss / num_steps,
        "train_ud_case_loss": ud_case_loss / num_steps,
    }


def validate(model, loader, device, num_classes=4, eval_shift_diag=True):
    model.eval()
    dice_list = []
    ece_list = []
    brier_list = []
    ud_clean_vals = []
    ud_shift_vals = []
    ud_case_clean_vals = []
    ud_case_shift_vals = []

    with torch.no_grad():
        for step_idx, batch in enumerate(loader):
            images = batch["image"].to(device, non_blocking=True)
            consensus = batch["consensus"].numpy()
            soft_labels = batch["soft_label"].numpy()

            with autocast(device_type="cuda", enabled=(device.type == "cuda")):
                outputs = model(images)
                logits = outputs["seg_logits"]
                probs = torch.softmax(logits.float(), dim=1).cpu().numpy()

            if eval_shift_diag:
                ud_clean_vals.append(float(outputs["u_d_map"].float().mean().item()))
                ud_case_clean_vals.append(float(outputs["u_d_case"].float().mean().item()))
                gen = torch.Generator(device=device).manual_seed(1000 + step_idx)
                noise = torch.randn(images.shape, generator=gen, device=device, dtype=images.dtype)
                shifted = torch.clamp(images * 1.20 + noise * 0.08, 0.0, 1.0)
                with autocast(device_type="cuda", enabled=(device.type == "cuda")):
                    out_s = model(shifted)
                ud_shift_vals.append(float(out_s["u_d_map"].float().mean().item()))
                ud_case_shift_vals.append(float(out_s["u_d_case"].float().mean().item()))

            for i in range(images.size(0)):
                pred = np.argmax(probs[i], axis=0)
                dices = compute_dice_score(pred, consensus[i], num_classes)
                ece = compute_ece(probs[i], consensus[i])
                brier = compute_brier_score(probs[i], soft_labels[i])

                dice_list.append(dices)
                ece_list.append(ece)
                brier_list.append(brier)

    if not dice_list:
        return {"val_dice_mean": 0.0, "val_ece": 0.0, "val_brier": 0.0}

    stats = {
        "val_dice_mean": float(np.mean([d["dice_mean"] for d in dice_list])),
        "val_dice_pancreas": float(np.mean([d.get("dice_pancreas", 0.0) for d in dice_list])),
        "val_dice_kidney": float(np.mean([d.get("dice_kidney", 0.0) for d in dice_list])),
        "val_dice_liver": float(np.mean([d.get("dice_liver", 0.0) for d in dice_list])),
        "val_ece": float(np.mean(ece_list)),
        "val_brier": float(np.mean(brier_list)),
    }
    if eval_shift_diag and ud_clean_vals:
        stats["val_ud_clean"] = float(np.mean(ud_clean_vals))
        stats["val_ud_shift"] = float(np.mean(ud_shift_vals))
        stats["val_ud_case_clean"] = float(np.mean(ud_case_clean_vals))
        stats["val_ud_case_shift"] = float(np.mean(ud_case_shift_vals))
    return stats


def validate_full_volume(
    model,
    fullvol_dataset,
    device,
    patch_size=(64, 128, 128),
    overlap=0.5,
    sw_batch_size=4,
    num_classes=4,
    compute_surface=False,
):
    """Leak-free full-volume 3D Gaussian-weighted sliding-window validation."""
    model.eval()
    dice_list = []
    mr_dice_list = []
    ece_list = []
    brier_list = []
    hd95_list = []
    nsd_list = []
    ged_list = []

    with torch.no_grad():
        for idx in range(len(fullvol_dataset)):
            item = fullvol_dataset[idx]
            img = item["image"]  # (1, D, H, W)
            consensus = item["consensus"].numpy()
            soft_label = item["soft_label"].numpy()
            spacing_zyx = tuple(float(s) for s in item["spacing_zyx"].tolist())

            out = sliding_window_inference_3d(
                model,
                img,
                patch_size=patch_size,
                overlap=overlap,
                sw_batch_size=sw_batch_size,
                device=device,
                use_amp=(device.type == "cuda"),
            )
            probs = out["seg_probs"].numpy()
            pred = np.argmax(probs, axis=0)

            dice_list.append(compute_dice_score(pred, consensus, num_classes))
            # Subsample background slightly or compute exact on foreground-padded volume
            ece_list.append(compute_ece(probs, consensus))
            brier_list.append(compute_brier_score(probs, soft_label))

            if "raters" in item:
                raters = item["raters"].numpy()
                mr_dice_list.append(compute_multi_rater_dice(pred, raters, num_classes))
                ged_list.append(compute_ged(pred, raters, num_classes))

            if compute_surface:
                surf = compute_surface_metrics(pred, consensus, spacing_zyx=spacing_zyx, num_classes=num_classes)
                if surf["hd95_mean"] is not None:
                    hd95_list.append(surf["hd95_mean"])
                nsd_list.append(surf["nsd_mean"])

    if not dice_list:
        return {"val_dice_mean": 0.0, "val_ece": 0.0, "val_brier": 0.0}

    stats = {
        "val_dice_mean": float(np.mean([d["dice_mean"] for d in dice_list])),
        "val_dice_pancreas": float(np.mean([d.get("dice_pancreas", 0.0) for d in dice_list])),
        "val_dice_kidney": float(np.mean([d.get("dice_kidney", 0.0) for d in dice_list])),
        "val_dice_liver": float(np.mean([d.get("dice_liver", 0.0) for d in dice_list])),
        "val_ece": float(np.mean(ece_list)),
        "val_brier": float(np.mean(brier_list)),
    }
    if mr_dice_list:
        stats["val_mr_dice_mean"] = float(np.mean([d["mr_dice_mean"] for d in mr_dice_list]))
    if ged_list:
        stats["val_ged"] = float(np.mean(ged_list))
    if hd95_list:
        stats["val_hd95_mm"] = float(np.mean(hd95_list))
    if nsd_list:
        stats["val_nsd_2mm"] = float(np.mean(nsd_list))
    return stats


def main():
    parser = argparse.ArgumentParser(description="DUAL-Seg Standardized Benchmark Training")
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{cfg.get('experiment_name')}] Starting on device: {device}")

    data_cfg = cfg["data"]
    train_cases = data_cfg.get("train_cases")
    val_cases = data_cfg.get("val_cases")
    patch_size = tuple(data_cfg.get("patch_size", [32, 128, 128]))
    roi_dir = data_cfg.get("roi_dir")
    cache_in_ram = bool(data_cfg.get("cache_in_ram", True))
    eval_mode = data_cfg.get("eval_mode", "patch")  # "patch" or "sliding_window"
    sw_overlap = float(data_cfg.get("sw_overlap", 0.5))
    sw_batch_size = int(data_cfg.get("sw_batch_size", 4))

    train_dataset = CURVASDataset(
        data_dir=data_cfg["data_dir"],
        split="train",
        cases=train_cases,
        patch_size=patch_size,
        samples_per_volume=data_cfg.get("samples_per_volume", 6),
        roi_dir=roi_dir,
        augment=data_cfg.get("augment", True),
        fg_prob=data_cfg.get("fg_prob", 0.65),
        cache_in_ram=cache_in_ram,
    )
    if eval_mode == "sliding_window":
        resolved_roi = roi_dir if roi_dir else os.path.join(data_cfg["data_dir"], "preprocessed_rois")
        val_fullvol_dataset = CURVASFullVolumeDataset(
            roi_dir=resolved_roi,
            cases=val_cases,
            cache_in_ram=cache_in_ram,
        )
        val_loader = None
        print(
            f"Dataset loaded: {len(train_dataset.cases)} train cases ({len(train_dataset)} patches/epoch), "
            f"{len(val_fullvol_dataset.cases)} val full volumes (sliding-window overlap={sw_overlap})"
        )
    else:
        val_fullvol_dataset = None
        val_dataset = CURVASDataset(
            data_dir=data_cfg["data_dir"],
            split="validation",
            cases=val_cases,
            patch_size=patch_size,
            samples_per_volume=data_cfg.get("val_samples_per_volume", 4),
            roi_dir=roi_dir,
            augment=False,
            cache_in_ram=cache_in_ram,
        )
        val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0 if cache_in_ram else 1)
        print(
            f"Dataset loaded: {len(train_dataset.cases)} train cases ({len(train_dataset)} patches/epoch), "
            f"{len(val_dataset.cases)} val cases ({len(val_dataset)} deterministic patches)"
        )

    num_workers = int(data_cfg.get("num_workers", 2))
    train_loader = DataLoader(
        train_dataset,
        batch_size=data_cfg.get("batch_size", 2),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )

    model_cfg = cfg["model"]
    disentangle_mode = model_cfg.get("disentangle_mode", "legacy")
    detach_heads = model_cfg.get("detach_uncertainty_heads", True)
    model = DUALSeg(
        in_channels=model_cfg.get("in_channels", 1),
        num_classes=model_cfg.get("num_classes", 4),
        base_channels=model_cfg.get("base_channels", 24),
        channel_mults=tuple(model_cfg.get("channel_mults", [1, 2, 4, 8])),
        disentangle_mode=disentangle_mode,
        detach_uncertainty_heads=detach_heads,
        app_channels=int(model_cfg.get("app_channels", 10)),
        use_energy_residual=bool(model_cfg.get("use_energy_residual", True)),
        use_signed_app=bool(model_cfg.get("use_signed_app", False)),
        use_bottleneck_attn=bool(model_cfg.get("use_bottleneck_attn", False)),
        use_deep_supervision=bool(model_cfg.get("use_deep_supervision", False)),
    ).to(device)

    train_cfg = cfg["training"]
    lambda_a = float(train_cfg.get("lambda_a", 1.0))
    lambda_d = float(train_cfg.get("lambda_d", 1.0))
    criterion = DUALSegLoss(
        lambda_a=lambda_a,
        lambda_d=lambda_d,
        lambda_anat=float(train_cfg.get("lambda_anat", 0.05 if disentangle_mode == "v2" else 0.2)),
        lambda_case=float(train_cfg.get("lambda_case", 0.5)),
        lambda_ua_inv=float(train_cfg.get("lambda_ua_inv", 0.5)),
        lambda_decorr=float(train_cfg.get("lambda_decorr", 0.05)),
        ua_pos_weight=float(train_cfg.get("ua_pos_weight", 5.0)),
        disentangle_mode=disentangle_mode,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("learning_rate", 3e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-5)),
    )
    max_epochs = int(train_cfg.get("epochs", 100))
    scheduler = CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)
    scaler = GradScaler("cuda", enabled=(train_cfg.get("amp", True) and device.type == "cuda"))

    early_stop_patience = int(train_cfg.get("early_stop_patience", 18))
    min_delta = 0.002
    patience_counter = 0

    best_dice = -1.0
    best_epoch = 0
    os.makedirs(cfg["output"]["checkpoint_dir"], exist_ok=True)
    os.makedirs(cfg["output"]["report_dir"], exist_ok=True)
    best_path = os.path.join(cfg["output"]["checkpoint_dir"], "best_model.pth")

    run_perturbed = (lambda_d > 0.0) or (disentangle_mode == "v2" and lambda_a > 0.0)
    print(
        f"Mode: {disentangle_mode} (detach={detach_heads}, perturbed_pass={run_perturbed}) | "
        f"Max Epochs: {max_epochs} | Patience: {early_stop_patience}"
    )

    history = []
    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        train_stats = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            criterion,
            device,
            grad_accum_steps=int(train_cfg.get("gradient_accumulation_steps", 2)),
            disentangle_mode=disentangle_mode,
            detach_uncertainty_heads=detach_heads,
            run_perturbed_pass=run_perturbed,
        )
        if eval_mode == "sliding_window":
            val_interval = int(train_cfg.get("val_interval", 2))
            do_val = (epoch == 1) or (epoch % val_interval == 0) or (epoch == max_epochs)
            if do_val:
                val_stats = validate_full_volume(
                    model,
                    val_fullvol_dataset,
                    device,
                    patch_size=patch_size,
                    overlap=sw_overlap,
                    sw_batch_size=sw_batch_size,
                    num_classes=model_cfg.get("num_classes", 4),
                    compute_surface=False,
                )
            else:
                scheduler.step()
                elapsed = time.time() - t0
                curr_lr = optimizer.param_groups[0]["lr"]
                print(
                    f"Epoch [{epoch:03d}/{max_epochs:03d}] ({elapsed:.1f}s, lr: {curr_lr:.6f}) | "
                    f"Loss: {train_stats['train_loss']:.4f} (seg:{train_stats['train_seg_loss']:.3f}, "
                    f"ua:{train_stats['train_ua_loss']:.3f}, ud:{train_stats['train_ud_loss']:.3f})",
                    flush=True,
                )
                continue
        else:
            val_stats = validate(
                model,
                val_loader,
                device,
                num_classes=model_cfg.get("num_classes", 4),
                eval_shift_diag=(disentangle_mode == "v2" and lambda_d > 0.0),
            )
        scheduler.step()
        elapsed = time.time() - t0

        curr_lr = optimizer.param_groups[0]["lr"]
        ud_str = ""
        if "val_ud_clean" in val_stats:
            ud_str = f" | U_D(clean/shift): {val_stats['val_ud_clean']:.3f}/{val_stats['val_ud_shift']:.3f}"
        print(
            f"Epoch [{epoch:03d}/{max_epochs:03d}] ({elapsed:.1f}s, lr: {curr_lr:.6f}) | "
            f"Loss: {train_stats['train_loss']:.4f} (seg:{train_stats['train_seg_loss']:.3f}, "
            f"ua:{train_stats['train_ua_loss']:.3f}, ud:{train_stats['train_ud_loss']:.3f}) | "
            f"Val Dice: {val_stats['val_dice_mean']:.4f} "
            f"(P:{val_stats['val_dice_pancreas']:.3f}, K:{val_stats['val_dice_kidney']:.3f}, L:{val_stats['val_dice_liver']:.3f}) | "
            f"ECE: {val_stats['val_ece']:.4f}{ud_str}",
            flush=True,
        )

        history.append({"epoch": epoch, **train_stats, **val_stats})

        if val_stats["val_dice_mean"] > (best_dice + min_delta):
            best_dice = val_stats["val_dice_mean"]
            best_epoch = epoch
            patience_counter = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_stats": val_stats,
                    "config": cfg,
                },
                best_path,
            )
            print(f"  --> [*] New Best Dice: {best_dice:.4f} at epoch {epoch}, saved to {best_path}", flush=True)
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                print(
                    f"\n[Early Stopping] No improvement for {early_stop_patience} epochs. "
                    f"Best Dice: {best_dice:.4f} (Epoch {best_epoch}).",
                    flush=True,
                )
                break

        log_path = os.path.join(cfg["output"]["report_dir"], "training_metrics.json")
        with open(log_path, "w") as f:
            json.dump(
                {
                    "experiment_name": cfg.get("experiment_name"),
                    "disentangle_mode": disentangle_mode,
                    "last_epoch": epoch,
                    "best_epoch": best_epoch,
                    "best_dice": best_dice,
                    "val_stats": val_stats,
                    "stopped_early": bool(patience_counter >= early_stop_patience),
                },
                f,
                indent=2,
            )

    print(f"[{cfg.get('experiment_name')}] Completed! Best Model: {best_path} (Dice: {best_dice:.4f} @ Epoch {best_epoch})\n", flush=True)


if __name__ == "__main__":
    main()
