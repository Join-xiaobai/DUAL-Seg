"""
Unified Trainer for Same-Backbone External Uncertainty Baselines:
- `mc_dropout`: MCDropoutUNet3D (trained with multi-rater Soft Dice + Soft CE)
- `evidential`: EvidentialUNet3D (trained with EvidentialSegLoss: Dir expected MSE + annealed KL + Soft Dice)
- `standard`: Deterministic 3D Residual U-Net (used for Deep Ensemble members across seeds)

Uses the EXACT same compact 2mm RAM-cached dataset, isometric 3D augmentation,
optimizer/LR schedule, and leak-free 3D Gaussian sliding-window validation as DUAL-Seg.
"""

import os
import json
import time
import yaml
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.train import set_seed
from src.datasets.curvas_dataset import CURVASDataset, CURVASFullVolumeDataset
from src.losses.disentangled_loss import SoftDiceLoss, SoftCrossEntropyLoss
from src.models.baselines import MCDropoutUNet3D, EvidentialUNet3D, EvidentialSegLoss
from src.metrics.evaluation import compute_dice_score, compute_ece, compute_brier_score
from src.utils.sliding_window import _build_gaussian_weight, _compute_steps


@torch.no_grad()
def sliding_window_baseline_probs(
    model: torch.nn.Module,
    volume: torch.Tensor,
    method: str,
    patch_size=(64, 128, 128),
    overlap=0.5,
    sw_batch_size=4,
    device=torch.device("cuda"),
    use_amp=True,
) -> np.ndarray:
    """Fast deterministic full-volume 3D Gaussian sliding-window probabilities for validation."""
    vol = volume.unsqueeze(0) if volume.ndim == 4 else volume
    _, _, D, H, W = vol.shape
    pd, ph, pw = patch_size
    pad_d, pad_h, pad_w = max(0, pd - D), max(0, ph - H), max(0, pw - W)
    if pad_d > 0 or pad_h > 0 or pad_w > 0:
        vol = F.pad(vol, (0, pad_w, 0, pad_h, 0, pad_d), mode="constant", value=0.0)
    _, _, pD, pH, pW = vol.shape

    coords = [
        (z, y, x)
        for z in _compute_steps(pD, pd, overlap)
        for y in _compute_steps(pH, ph, overlap)
        for x in _compute_steps(pW, pw, overlap)
    ]
    num_classes = getattr(model, "num_classes", 4)
    acc = torch.zeros((num_classes, pD, pH, pW), dtype=torch.float32)
    w_acc = torch.zeros((pD, pH, pW), dtype=torch.float32)
    gw = _build_gaussian_weight(patch_size)

    model.eval()
    for start in range(0, len(coords), sw_batch_size):
        bcoords = coords[start : start + sw_batch_size]
        patches = torch.cat(
            [vol[:, :, z : z + pd, y : y + ph, x : x + pw] for (z, y, x) in bcoords], dim=0
        ).to(device, non_blocking=True)
        with autocast(device_type="cuda", enabled=(use_amp and device.type == "cuda")):
            out = model(patches)
        if method == "evidential":
            pb = out["seg_probs"].float().cpu()
        else:
            pb = F.softmax(out["seg_logits"].float(), dim=1).cpu()
        for i, (z, y, x) in enumerate(bcoords):
            acc[:, z : z + pd, y : y + ph, x : x + pw] += pb[i] * gw
            w_acc[z : z + pd, y : y + ph, x : x + pw] += gw

    probs = (acc / w_acc.clamp(min=1e-6).unsqueeze(0))[:, :D, :H, :W].numpy()
    return probs


def validate_baseline_fullvol(model, fv_ds, method, device, patch_size, overlap=0.5, sw_batch_size=4):
    dices, eces, briers = [], [], []
    for idx in range(len(fv_ds)):
        item = fv_ds[idx]
        probs = sliding_window_baseline_probs(
            model, item["image"], method, patch_size=patch_size, overlap=overlap,
            sw_batch_size=sw_batch_size, device=device, use_amp=(device.type == "cuda"),
        )
        pred = np.argmax(probs, axis=0)
        cons = item["consensus"].numpy()
        soft = item["soft_label"].numpy()
        dices.append(compute_dice_score(pred, cons, num_classes=4))
        eces.append(compute_ece(probs, cons))
        briers.append(compute_brier_score(probs, soft))
    return {
        "val_dice_mean": float(np.mean([d["dice_mean"] for d in dices])),
        "val_dice_pancreas": float(np.mean([d["dice_pancreas"] for d in dices])),
        "val_dice_kidney": float(np.mean([d["dice_kidney"] for d in dices])),
        "val_dice_liver": float(np.mean([d["dice_liver"] for d in dices])),
        "val_ece": float(np.mean(eces)),
        "val_brier": float(np.mean(briers)),
    }


def main():
    parser = argparse.ArgumentParser(description="Train same-backbone external uncertainty baseline")
    parser.add_argument("--config", required=True, help="Base YAML config (e.g., exp7_dualseg_v22_fullvol_2mm.yaml)")
    parser.add_argument("--method", required=True, choices=["mc_dropout", "evidential", "standard"])
    parser.add_argument("--out_dir", required=True, help="Directory to save checkpoint and training metrics")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--dropout_p", type=float, default=0.15)
    parser.add_argument("--kl_weight", type=float, default=0.2)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    patch_size = tuple(data_cfg.get("patch_size", [64, 128, 128]))
    roi_dir = data_cfg.get("roi_dir") or os.path.join(data_cfg["data_dir"], "preprocessed_fullvol_2mm")
    sw_overlap = float(data_cfg.get("sw_overlap", 0.5))
    sw_batch_size = int(data_cfg.get("sw_batch_size", 4))

    train_ds = CURVASDataset(
        data_dir=data_cfg["data_dir"],
        split="train",
        cases=data_cfg["train_cases"],
        patch_size=patch_size,
        samples_per_volume=data_cfg.get("samples_per_volume", 6),
        roi_dir=roi_dir,
        augment=True,
        fg_prob=data_cfg.get("fg_prob", 0.70),
        cache_in_ram=bool(data_cfg.get("cache_in_ram", True)),
    )
    val_fv = CURVASFullVolumeDataset(
        roi_dir=roi_dir,
        cases=data_cfg["val_cases"],
        cache_in_ram=bool(data_cfg.get("cache_in_ram", True)),
    )
    num_workers = int(data_cfg.get("num_workers", 2))
    train_loader = DataLoader(
        train_ds,
        batch_size=data_cfg.get("batch_size", 2),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )

    base_ch = int(model_cfg.get("base_channels", 24))
    mults = tuple(model_cfg.get("channel_mults", [1, 2, 4, 8]))
    if args.method == "mc_dropout":
        model = MCDropoutUNet3D(base_channels=base_ch, channel_mults=mults, dropout_p=args.dropout_p).to(device)
    elif args.method == "standard":
        model = MCDropoutUNet3D(base_channels=base_ch, channel_mults=mults, dropout_p=0.0).to(device)
    else:
        model = EvidentialUNet3D(base_channels=base_ch, channel_mults=mults).to(device)

    dice_loss = SoftDiceLoss()
    ce_loss = SoftCrossEntropyLoss()
    edl_loss = EvidentialSegLoss(kl_weight=args.kl_weight, anneal_epochs=20)

    max_epochs = int(args.epochs if args.epochs is not None else train_cfg.get("epochs", 80))
    val_interval = int(train_cfg.get("val_interval", 4))
    early_stop_patience = int(train_cfg.get("early_stop_patience", 8))
    grad_accum = int(train_cfg.get("gradient_accumulation_steps", 2))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("learning_rate", 5e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-5)),
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)
    scaler = GradScaler("cuda", enabled=(train_cfg.get("amp", True) and device.type == "cuda"))

    os.makedirs(args.out_dir, exist_ok=True)
    best_path = os.path.join(args.out_dir, "best_model.pth")
    metrics_path = os.path.join(args.out_dir, "training_metrics.json")

    best_dice = -1.0
    best_epoch = 0
    patience = 0
    print(
        f"[Baseline:{args.method} seed={seed}] Device={device} | Train={len(train_ds.cases)} cases "
        f"({len(train_ds)} patches/ep) | Val={len(val_fv)} full vols | Epochs={max_epochs}",
        flush=True,
    )

    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()
        optimizer.zero_grad()
        loss_sum = 0.0

        for step, batch in enumerate(train_loader):
            imgs = batch["image"].to(device, non_blocking=True)
            soft = batch["soft_label"].to(device, non_blocking=True)

            with autocast(device_type="cuda", enabled=(device.type == "cuda")):
                out = model(imgs)
                if args.method == "evidential":
                    l_val = edl_loss(out, soft, epoch=epoch)["loss_total"]
                else:
                    logits = out["seg_logits"]
                    probs = F.softmax(logits, dim=1)
                    l_val = ce_loss(logits, soft) + dice_loss(probs, soft)
                loss = l_val / grad_accum

            scaler.scale(loss).backward()
            if (step + 1) % grad_accum == 0 or (step + 1) == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            loss_sum += float(l_val.item())

        scheduler.step()
        avg_loss = loss_sum / max(len(train_loader), 1)
        do_val = (epoch == 1) or (epoch % val_interval == 0) or (epoch == max_epochs)
        if not do_val:
            print(
                f"Epoch [{epoch:03d}/{max_epochs:03d}] ({time.time()-t0:.1f}s, lr:{optimizer.param_groups[0]['lr']:.6f}) | "
                f"Loss: {avg_loss:.4f}",
                flush=True,
            )
            continue

        val_stats = validate_baseline_fullvol(
            model, val_fv, args.method, device, patch_size, overlap=sw_overlap, sw_batch_size=sw_batch_size
        )
        print(
            f"Epoch [{epoch:03d}/{max_epochs:03d}] ({time.time()-t0:.1f}s, lr:{optimizer.param_groups[0]['lr']:.6f}) | "
            f"Loss: {avg_loss:.4f} | Val Dice: {val_stats['val_dice_mean']:.4f} "
            f"(P:{val_stats['val_dice_pancreas']:.3f}, K:{val_stats['val_dice_kidney']:.3f}, L:{val_stats['val_dice_liver']:.3f}) | "
            f"ECE: {val_stats['val_ece']:.4f}",
            flush=True,
        )

        if val_stats["val_dice_mean"] > best_dice + 0.002:
            best_dice = val_stats["val_dice_mean"]
            best_epoch = epoch
            patience = 0
            torch.save(
                {
                    "method": args.method,
                    "seed": seed,
                    "epoch": epoch,
                    "dropout_p": args.dropout_p if args.method == "mc_dropout" else 0.0,
                    "model_state_dict": model.state_dict(),
                    "val_stats": val_stats,
                    "config": cfg,
                },
                best_path,
            )
            print(f"  --> [*] New Best Dice: {best_dice:.4f} @ Ep {epoch} -> {best_path}", flush=True)
        else:
            patience += 1
            if patience >= early_stop_patience:
                print(f"[Early Stopping] Best Dice: {best_dice:.4f} @ Ep {best_epoch}", flush=True)
                break

        with open(metrics_path, "w") as f:
            json.dump(
                {
                    "method": args.method,
                    "seed": seed,
                    "last_epoch": epoch,
                    "best_epoch": best_epoch,
                    "best_dice": best_dice,
                    "val_stats": val_stats,
                },
                f,
                indent=2,
            )

    print(f"[Baseline:{args.method}] Completed! Best Dice={best_dice:.4f} @ Ep {best_epoch}", flush=True)


if __name__ == "__main__":
    main()
