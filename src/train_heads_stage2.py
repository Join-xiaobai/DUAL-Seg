"""
Stage-2 Frozen-Backbone Uncertainty Head Calibration & Disentanglement Trainer (v2.1).

Why Stage-2 frozen-backbone training:
1. Guarantees 100% identical segmentation Dice to the best segmentation checkpoint (zero task conflict).
2. Locks exact stationary clean EMA feature statistics (RunningFeatureStats) before head optimization.
3. Converges U_A, U_D (dense), U_D (case), and Mahalanobis-residual scalars cleanly in ~5 minutes on 2080 Ti.
"""

import os
import json
import time
import yaml
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import roc_auc_score

from src.models.dual_seg import DUALSeg
from src.datasets.curvas_dataset import CURVASDataset
from src.losses.disentangled_loss import DUALSegLoss
from src.train import set_seed, generate_training_domain_shift
from src.metrics.evaluation import compute_dice_score, compute_ece


BACKBONE_PREFIXES = (
    "enc0.", "enc1.", "enc2.", "bottleneck.", "bn_attn.",
    "up2.", "dec2.", "up1.", "dec1.", "up0.", "dec0.",
    "seg_head.", "ds_head1.", "ds_head2.",
)


@torch.no_grad()
def fit_clean_domain_stats(model: DUALSeg, loader: DataLoader, device: torch.device, passes: int = 2):
    """Estimates exact stationary in-domain EMA statistics from clean training scans."""
    model.eval()
    for p in range(passes):
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            with autocast(device_type="cuda", enabled=(device.type == "cuda")):
                model(images, update_domain_stats=True, no_grad_backbone=True)
    print(f"Stationary clean domain EMA statistics locked ({passes} passes).", flush=True)


@torch.no_grad()
def evaluate_stage2(model: DUALSeg, val_loader: DataLoader, device: torch.device, num_classes: int = 4):
    model.eval()
    dices = []
    eces = []
    ua_all, amb_all = [], []
    ud_all, shift_all = [], []
    ud_case_all, case_shift_all = [], []

    for step_idx, batch in enumerate(val_loader):
        images = batch["image"].to(device, non_blocking=True)
        consensus = batch["consensus"].numpy()[0]
        rater_ent = batch["rater_entropy"].numpy()[0]

        with autocast(device_type="cuda", enabled=(device.type == "cuda")):
            out_c = model(images, update_domain_stats=False, no_grad_backbone=True)
            probs_c = torch.softmax(out_c["seg_logits"].float(), dim=1).cpu().numpy()[0]

        pred_c = np.argmax(probs_c, axis=0)
        dices.append(compute_dice_score(pred_c, consensus, num_classes)["dice_mean"])
        eces.append(compute_ece(probs_c, consensus))

        ua_c = out_c["u_a_map"].float().cpu().numpy()[0, 0]
        ud_c = out_c["u_d_map"].float().cpu().numpy()[0, 0]
        ud_case_c = float(out_c["u_d_case"].float().cpu().item())

        # Validation diagnostic shift (uses only training shift families, NOT held-out Gate 4 unseen shifts)
        gen = torch.Generator(device=device).manual_seed(42 + step_idx)
        mode = step_idx % 4
        if mode == 0:
            n = torch.randn(images.shape, generator=gen, device=device, dtype=images.dtype) * 0.10
            shifted = torch.clamp(images + n, 0.0, 1.0)
        elif mode == 1:
            shifted = torch.clamp(images.clamp(min=1e-5) ** 1.45, 0.0, 1.0)
        elif mode == 2:
            shifted = torch.clamp(images * 1.25 - 0.05, 0.0, 1.0)
        else:
            shifted = torch.nn.functional.avg_pool3d(images, kernel_size=3, stride=1, padding=1)

        with autocast(device_type="cuda", enabled=(device.type == "cuda")):
            out_s = model(shifted, update_domain_stats=False, no_grad_backbone=True)
        ua_s = out_s["u_a_map"].float().cpu().numpy()[0, 0]
        ud_s = out_s["u_d_map"].float().cpu().numpy()[0, 0]
        ud_case_s = float(out_s["u_d_case"].float().cpu().item())

        mask = (consensus > 0) | (rater_ent > 0.05)
        if mask.sum() > 0:
            amb_bin = (rater_ent[mask] > 0.15).astype(np.int32)
            ua_all.append(np.concatenate([ua_c[mask], ua_s[mask]]))
            amb_all.append(np.concatenate([amb_bin, amb_bin]))
            ud_all.append(np.concatenate([ud_c[mask], ud_s[mask]]))
            shift_all.append(np.concatenate([np.zeros_like(amb_bin), np.ones_like(amb_bin)]))

        ud_case_all.extend([ud_case_c, ud_case_s])
        case_shift_all.extend([0, 1])

    ua_arr = np.concatenate(ua_all)
    amb_arr = np.concatenate(amb_all)
    ud_arr = np.concatenate(ud_all)
    sh_arr = np.concatenate(shift_all)

    ua_auc = float(roc_auc_score(amb_arr, ua_arr))
    ud_auc = float(roc_auc_score(sh_arr, ud_arr))
    ud_case_auc = float(roc_auc_score(case_shift_all, ud_case_all))

    return {
        "val_dice_mean": float(np.mean(dices)),
        "val_ece": float(np.mean(eces)),
        "val_ua_auc": ua_auc,
        "val_ud_auc": ud_auc,
        "val_ud_case_auc": ud_case_auc,
        "val_ud_clean": float(ud_arr[sh_arr == 0].mean()),
        "val_ud_shift": float(ud_arr[sh_arr == 1].mean()),
    }


def main():
    parser = argparse.ArgumentParser(description="Stage-2 Frozen-Backbone Uncertainty Head Fine-Tuning")
    parser.add_argument("--config", required=True)
    parser.add_argument("--backbone_ckpt", required=True)
    parser.add_argument("--out_ckpt", required=True)
    parser.add_argument("--out_report", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--min_save_epoch", type=int, default=15, help="Uniform warmup guard before locking best Stage-2 head weights")
    parser.add_argument("--use_signed_app", action="store_true", help="Enable v2.2 signed+abs appearance deviations")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    patch_size = tuple(data_cfg.get("patch_size", [32, 128, 128]))
    roi_dir = data_cfg.get("roi_dir")
    cache_in_ram = bool(data_cfg.get("cache_in_ram", True))
    use_signed_app = bool(args.use_signed_app or model_cfg.get("use_signed_app", False))

    train_dataset = CURVASDataset(
        data_dir=data_cfg["data_dir"],
        split="train",
        cases=data_cfg["train_cases"],
        patch_size=patch_size,
        samples_per_volume=data_cfg.get("samples_per_volume", 6),
        roi_dir=roi_dir,
        augment=True,
        fg_prob=data_cfg.get("fg_prob", 0.65),
        cache_in_ram=cache_in_ram,
    )
    val_dataset = CURVASDataset(
        data_dir=data_cfg["data_dir"],
        split="validation",
        cases=data_cfg["val_cases"],
        patch_size=patch_size,
        samples_per_volume=4,
        roi_dir=roi_dir,
        augment=False,
        cache_in_ram=cache_in_ram,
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
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0 if cache_in_ram else 1)

    model = DUALSeg(
        in_channels=model_cfg.get("in_channels", 1),
        num_classes=model_cfg.get("num_classes", 4),
        base_channels=model_cfg.get("base_channels", 24),
        channel_mults=tuple(model_cfg.get("channel_mults", [1, 2, 4, 8])),
        disentangle_mode="v2",
        detach_uncertainty_heads=True,
        app_channels=10,
        use_energy_residual=bool(model_cfg.get("use_energy_residual", True)),
        use_signed_app=use_signed_app,
        use_bottleneck_attn=bool(model_cfg.get("use_bottleneck_attn", False)),
        use_deep_supervision=bool(model_cfg.get("use_deep_supervision", False)),
    ).to(device)

    # Load ONLY frozen segmentation backbone weights from best checkpoint
    src_ckpt = torch.load(args.backbone_ckpt, map_location=device, weights_only=False)
    src_sd = src_ckpt["model_state_dict"]
    backbone_sd = {k: v for k, v in src_sd.items() if k.startswith(BACKBONE_PREFIXES)}
    missing, unexpected = model.load_state_dict(backbone_sd, strict=False)
    print(f"Loaded {len(backbone_sd)} frozen backbone tensors from {args.backbone_ckpt} (unexpected={len(unexpected)}).", flush=True)

    model.freeze_backbone()
    fit_clean_domain_stats(model, train_loader, device, passes=2)

    criterion = DUALSegLoss(
        lambda_a=float(train_cfg.get("lambda_a", 1.0)),
        lambda_d=float(train_cfg.get("lambda_d", 1.0)),
        lambda_anat=0.0,
        lambda_case=float(train_cfg.get("lambda_case", 0.5)),
        lambda_ua_inv=float(train_cfg.get("lambda_ua_inv", 0.5)),
        lambda_decorr=float(train_cfg.get("lambda_decorr", 0.05)),
        ua_pos_weight=float(train_cfg.get("ua_pos_weight", 5.0)),
        disentangle_mode="v2",
    )

    head_params = model.uncertainty_head_parameters()
    optimizer = torch.optim.AdamW(head_params, lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = GradScaler("cuda", enabled=(device.type == "cuda"))

    os.makedirs(os.path.dirname(args.out_ckpt), exist_ok=True)
    os.makedirs(os.path.dirname(args.out_report), exist_ok=True)

    # Update saved config metadata for v2.1 / v2.2 auto-detection
    cfg_v21 = json.loads(json.dumps(cfg))
    cfg_v21["experiment_name"] = cfg.get("experiment_name", "dualseg_stage2") + ("_v22" if use_signed_app else "_v21")
    cfg_v21["model"]["app_channels"] = 10
    cfg_v21["model"]["use_energy_residual"] = True
    cfg_v21["model"]["use_signed_app"] = use_signed_app

    best_score = -1.0
    best_epoch = 0
    best_stats = {}

    print(f"Starting Stage-2 Uncertainty Head Fine-Tuning ({args.epochs} epochs, lr={args.lr})...", flush=True)
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.ua_head.train()
        model.ud_dense_head.train()
        model.ud_case_head.train()
        model.freeze_backbone()  # ensures backbone stays in eval()

        ua_losses, ud_losses, case_losses = [], [], []
        optimizer.zero_grad()
        for step, batch in enumerate(train_loader):
            images = batch["image"].to(device, non_blocking=True)
            soft_labels = batch["soft_label"].to(device, non_blocking=True)
            rater_entropy = batch["rater_entropy"].to(device, non_blocking=True)
            batch_device = {"soft_label": soft_labels, "rater_entropy": rater_entropy}

            perturb_images, shift_mask, shift_case_target = generate_training_domain_shift(images)

            with autocast(device_type="cuda", enabled=(device.type == "cuda")):
                out_c = model(images, update_domain_stats=False, no_grad_backbone=True)
                out_p = model(perturb_images, update_domain_stats=False, no_grad_backbone=True)
                losses = criterion(
                    out_c,
                    batch_device,
                    perturb_outputs=out_p,
                    shift_mask=shift_mask,
                    shift_case_target=shift_case_target,
                )
                head_loss = (
                    criterion.lambda_a * losses["loss_a"]
                    + criterion.lambda_d * (losses["loss_d"] + criterion.lambda_case * losses["loss_d_case"])
                )

            scaler.scale(head_loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

            ua_losses.append(losses["loss_a"].item())
            ud_losses.append(losses["loss_d"].item())
            case_losses.append(losses["loss_d_case"].item())

        scheduler.step()
        val_stats = evaluate_stage2(model, val_loader, device, num_classes=model_cfg.get("num_classes", 4))
        score = 0.5 * val_stats["val_ua_auc"] + 0.5 * val_stats["val_ud_auc"]
        dt = time.time() - t0

        print(
            f"Stage2 Epoch [{epoch:02d}/{args.epochs:02d}] ({dt:.1f}s) | "
            f"ua_loss:{np.mean(ua_losses):.3f} ud_loss:{np.mean(ud_losses):.3f} case:{np.mean(case_losses):.3f} | "
            f"Dice:{val_stats['val_dice_mean']:.4f} | "
            f"U_A AUC:{val_stats['val_ua_auc']:.4f} | U_D AUC:{val_stats['val_ud_auc']:.4f} "
            f"(case:{val_stats['val_ud_case_auc']:.3f}, clean/shift:{val_stats['val_ud_clean']:.3f}/{val_stats['val_ud_shift']:.3f})",
            flush=True,
        )

        if epoch >= args.min_save_epoch and score > best_score:
            best_score = score
            best_epoch = epoch
            best_stats = val_stats
            torch.save(
                {
                    "epoch": epoch,
                    "backbone_ckpt": args.backbone_ckpt,
                    "model_state_dict": model.state_dict(),
                    "val_stats": val_stats,
                    "config": cfg_v21,
                },
                args.out_ckpt,
            )
            print(f"  --> [*] New Best Uncertainty Score: {best_score:.4f} @ Ep {epoch}, saved to {args.out_ckpt}", flush=True)

    with open(args.out_report, "w") as f:
        json.dump(
            {
                "experiment_name": cfg_v21["experiment_name"],
                "backbone_ckpt": args.backbone_ckpt,
                "min_save_epoch": args.min_save_epoch,
                "best_epoch": best_epoch,
                "best_uncertainty_score": best_score,
                "best_val_stats": best_stats,
            },
            f,
            indent=2,
        )
    print(f"Stage-2 completed! Best ckpt: {args.out_ckpt} (Score={best_score:.4f}, Dice={best_stats.get('val_dice_mean', 0):.4f})", flush=True)


if __name__ == "__main__":
    main()
