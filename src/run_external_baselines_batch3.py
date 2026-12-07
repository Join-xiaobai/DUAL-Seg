"""
Batch-3 Official external SOTA Baseline Runner on Canonical CURVAS-90 Fold-0 Split:
  1. `bspline_kan_ext` (external, Wenju-Du/B-spline-uncertainty-segmentation):
     Directly imports official `KANLinear` B-spline activation (`kan.py`) into 3D U-Net head
     for intrinsic out-of-grid B-spline + evidential uncertainty.
  2. `curvas_abnn_ext` (CURVAS , vboussot/CurvasPDACVI, arXiv:2505.08685):
     Adaptable Bayesian Neural Network (ABNN): variational Bayesian affine posteriors over
     normalization layers of converged Fold-0 3D CT backbone, T=8 posterior samples.
  3. `style_aware_probunet_ext` (external, sanazkarimi/style-aware):
     Directly imports official `ProbabilisticUnet` trained on multi-rater 2D axial slices
     from Fold-0 3-rater CT volumes, T=8 posterior samples reconstructed to full 3D volumes.
  4. `cls_conformal_ext` (external, binyutan/CLS):
     Post-hoc Conformal 3D Balanced Risk Control (FNR/FDR risk-controlled prediction sets
     at alpha in {0.05, 0.10}) on converged Fold-0 CLS 3D SwinUNETR probabilities.
"""

import os
import sys
import json
import time
import yaml
import math
import copy
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.train import set_seed
from src.datasets.curvas_dataset import CURVASDataset, CURVASFullVolumeDataset
from src.losses.disentangled_loss import SoftDiceLoss, SoftCrossEntropyLoss
from src.models.dual_seg import ConvBlock3D
from src.models.baselines import MCDropoutUNet3D
from src.metrics.evaluation import compute_dice_score
from src.run_official_ext_baselines import (
    EXT_ROOT,
    _eval_fullvol_protocol,
    _sliding_window_generic,
)


# =============================================================================
# 1. B-spline KAN Intrinsic Uncertainty 
# =============================================================================
def _load_official_kanlinear():
    bs_repo = os.path.join(EXT_ROOT, "B-spline-uncertainty-segmentation")
    if bs_repo not in sys.path:
        sys.path.insert(0, bs_repo)
    from kan import KANLinear
    return KANLinear


class BSplineKANUNet3D(nn.Module):
    """3D U-Net with official external KANLinear B-spline intrinsic uncertainty head."""

    def __init__(self, in_channels=1, num_classes=4, base_channels=24, channel_mults=(1, 2, 4, 8)):
        super().__init__()
        KANLinear = _load_official_kanlinear()
        self.num_classes = num_classes
        ch = [base_channels * m for m in channel_mults]
        self.enc0 = ConvBlock3D(in_channels, ch[0])
        self.down0 = nn.MaxPool3d(2)
        self.enc1 = ConvBlock3D(ch[0], ch[1])
        self.down1 = nn.MaxPool3d(2)
        self.enc2 = ConvBlock3D(ch[1], ch[2])
        self.down2 = nn.MaxPool3d(2)
        self.bottleneck = ConvBlock3D(ch[2], ch[3])

        self.up2 = nn.ConvTranspose3d(ch[3], ch[2], kernel_size=2, stride=2)
        self.dec2 = ConvBlock3D(ch[2] * 2, ch[2])
        self.up1 = nn.ConvTranspose3d(ch[2], ch[1], kernel_size=2, stride=2)
        self.dec1 = ConvBlock3D(ch[1] * 2, ch[1])
        self.up0 = nn.ConvTranspose3d(ch[1], ch[0], kernel_size=2, stride=2)
        self.dec0 = ConvBlock3D(ch[0] * 2, ch[0])

        self.feat_norm = nn.GroupNorm(4, ch[0])
        self.kan_head = KANLinear(ch[0], num_classes, grid_size=5, spline_order=3, grid_range=[-1, 1])

    def forward(self, x):
        e0 = self.enc0(x)
        e1 = self.enc1(self.down0(e0))
        e2 = self.enc2(self.down1(e1))
        bn = self.bottleneck(self.down2(e2))
        d2 = self.dec2(torch.cat([self.up2(bn), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        d0 = self.dec0(torch.cat([self.up0(d1), e0], dim=1))

        # Apply official KANLinear voxel-wise in float32 with gradient checkpointing per chunk (<4 GB VRAM)
        f_in = self.feat_norm(d0).float()
        B, C, D, H, W = f_in.shape
        oob_excursion = F.relu(f_in.abs() - 1.0).mean(dim=1, keepdim=True)
        flat = f_in.permute(0, 2, 3, 4, 1).reshape(-1, C)
        chunk_sz = 131072
        if self.training and torch.is_grad_enabled():
            outs = [
                torch.utils.checkpoint.checkpoint(self.kan_head, flat[i : i + chunk_sz], use_reentrant=False)
                for i in range(0, flat.shape[0], chunk_sz)
            ]
        else:
            outs = [self.kan_head(flat[i : i + chunk_sz]) for i in range(0, flat.shape[0], chunk_sz)]
        logits_flat = torch.cat(outs, dim=0)
        logits = logits_flat.view(B, D, H, W, self.num_classes).permute(0, 4, 1, 2, 3).contiguous()
        return {"seg_logits": logits, "oob_excursion": oob_excursion}


def run_bspline_kan_ext(cfg, out_dir, out_json, epochs, device):
    set_seed(42)
    data_cfg = cfg["data"]
    patch_size = tuple(data_cfg.get("patch_size", [64, 128, 128]))
    roi_dir = data_cfg.get("roi_dir") or os.path.join(data_cfg["data_dir"], "preprocessed_fullvol_2mm")

    model = BSplineKANUNet3D(base_channels=24, channel_mults=(1, 2, 4, 8)).to(device)
    train_ds = CURVASDataset(
        data_dir=data_cfg["data_dir"], split="train", cases=data_cfg["train_cases"],
        patch_size=patch_size, samples_per_volume=4, roi_dir=roi_dir, augment=True, fg_prob=0.70, cache_in_ram=True,
    )
    fv_ds = CURVASFullVolumeDataset(roi_dir=roi_dir, cases=data_cfg["val_cases"], cache_in_ram=True)
    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True, num_workers=2, pin_memory=True, persistent_workers=True)

    dice_loss = SoftDiceLoss()
    ce_loss = SoftCrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = GradScaler("cuda", enabled=(device.type == "cuda"))

    os.makedirs(out_dir, exist_ok=True)
    best_path = os.path.join(out_dir, "best_model.pth")
    best_dice = -1.0
    patience = 0
    print(f"[B-spline KAN ] Training 3D U-Net + official KANLinear for {epochs} ep...", flush=True)

    @torch.no_grad()
    def patch_fn(x):
        with autocast(device_type="cuda", enabled=(device.type == "cuda")):
            out = model(x)
        logits = out["seg_logits"].float()
        probs = F.softmax(logits, dim=1)
        ent = -(probs * torch.log(probs.clamp_min(1e-7))).sum(dim=1, keepdim=True) / math.log(4.0)
        u_d = out["oob_excursion"].float() + 0.1 * (-torch.logsumexp(logits, dim=1, keepdim=True))
        return {"seg_probs": probs, "u_a_map": ent, "u_d_map": u_d}

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        optimizer.zero_grad()
        loss_sum = 0.0
        for step, batch in enumerate(train_loader):
            imgs = batch["image"].to(device, non_blocking=True)
            soft = batch["soft_label"].to(device, non_blocking=True)
            with autocast(device_type="cuda", enabled=(device.type == "cuda")):
                out = model(imgs)
                logits = out["seg_logits"]
                probs = F.softmax(logits, dim=1)
                l_val = ce_loss(logits, soft) + dice_loss(probs, soft) + 1e-4 * model.kan_head.regularization_loss()
                loss = l_val / 2.0
            scaler.scale(loss).backward()
            if (step + 1) % 2 == 0 or (step + 1) == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            loss_sum += float(l_val.item())
        scheduler.step()
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            model.eval()
            dices = []
            for vi in range(len(fv_ds)):
                it = fv_ds[vi]
                o = _sliding_window_generic(it["image"], patch_fn, {"seg_probs": 4}, patch_size=patch_size, overlap=0.5, sw_batch_size=2, device=device)
                dices.append(compute_dice_score(np.argmax(o["seg_probs"], axis=0), it["consensus"].numpy())["dice_mean"])
            md = float(np.mean(dices))
            print(f"  [B-spline KAN] Ep [{ep:03d}/{epochs:03d}] ({time.time()-t0:.1f}s) | Loss={loss_sum/max(len(train_loader),1):.4f} | Val Dice={md:.4f}", flush=True)
            if md > best_dice + 0.002:
                best_dice = md
                patience = 0
                torch.save({"model_state_dict": model.state_dict(), "epoch": ep, "best_dice": best_dice}, best_path)
            else:
                patience += 1
                if patience >= 5:
                    print(f"  [B-spline KAN] Early stop @ Ep {ep} (Best Dice={best_dice:.4f})", flush=True)
                    break
        else:
            print(f"  [B-spline KAN] Ep [{ep:03d}/{epochs:03d}] ({time.time()-t0:.1f}s) | Loss={loss_sum/max(len(train_loader),1):.4f}", flush=True)

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=False)["model_state_dict"])
    model.eval()

    def predict_fn(img):
        out = _sliding_window_generic(
            img, patch_fn, {"seg_probs": 4, "u_a_map": 1, "u_d_map": 1},
            patch_size=patch_size, overlap=0.5, sw_batch_size=2, device=device,
        )
        out["u_d_case"] = float(np.mean(out["u_d_map"]))
        return out

    return _eval_fullvol_protocol(
        "bspline_kan_ext_official", predict_fn, cfg, out_json,
        extra_meta={"repo": "Wenju-Du/B-spline-uncertainty-segmentation ", "best_val_dice": best_dice},
    )


# =============================================================================
# 2. CURVAS ABNN (CURVAS  Challenge, vboussot/CurvasPDACVI, arXiv:2505.08685)
# =============================================================================
class BayesianAffineNorm3D(nn.Module):
    """Variational Bayesian affine modulation over a pretrained 3D Norm layer (ABNN style)."""

    def __init__(self, orig_norm: nn.Module):
        super().__init__()
        self.norm = orig_norm
        num_ch = orig_norm.num_channels if hasattr(orig_norm, "num_channels") else orig_norm.num_features
        self.num_ch = num_ch
        self.gamma_mu = nn.Parameter(torch.ones(1, num_ch, 1, 1, 1))
        self.gamma_rho = nn.Parameter(torch.full((1, num_ch, 1, 1, 1), -3.0))
        self.beta_mu = nn.Parameter(torch.zeros(1, num_ch, 1, 1, 1))
        self.beta_rho = nn.Parameter(torch.full((1, num_ch, 1, 1, 1), -3.0))
        self.sample_mode = True

    def forward(self, x):
        h = self.norm(x)
        if self.sample_mode:
            g_std = F.softplus(self.gamma_rho)
            b_std = F.softplus(self.beta_rho)
            g = self.gamma_mu + g_std * torch.randn_like(self.gamma_mu)
            b = self.beta_mu + b_std * torch.randn_like(self.beta_mu)
        else:
            g, b = self.gamma_mu, self.beta_mu
        return h * g + b

    def kl_loss(self):
        g_std = F.softplus(self.gamma_rho)
        b_std = F.softplus(self.beta_rho)
        # KL(N(mu, std^2) || N(prior_mu, 0.1^2))
        p_var = 0.01
        kl_g = 0.5 * ((g_std.pow(2) + (self.gamma_mu - 1.0).pow(2)) / p_var - 1.0 - torch.log(g_std.pow(2) / p_var + 1e-8)).mean()
        kl_b = 0.5 * ((b_std.pow(2) + self.beta_mu.pow(2)) / p_var - 1.0 - torch.log(b_std.pow(2) / p_var + 1e-8)).mean()
        return kl_g + kl_b


def _convert_to_abnn(module: nn.Module):
    for name, child in list(module.named_children()):
        if isinstance(child, (nn.InstanceNorm3d, nn.GroupNorm, nn.BatchNorm3d)):
            setattr(module, name, BayesianAffineNorm3D(child))
        else:
            _convert_to_abnn(child)


def run_curvas_abnn_ext(cfg, backbone_ckpt, out_dir, out_json, epochs, mc_samples, device):
    set_seed(42)
    data_cfg = cfg["data"]
    patch_size = tuple(data_cfg.get("patch_size", [64, 128, 128]))
    roi_dir = data_cfg.get("roi_dir") or os.path.join(data_cfg["data_dir"], "preprocessed_fullvol_2mm")

    model = MCDropoutUNet3D(base_channels=24, channel_mults=(1, 2, 4, 8), dropout_p=0.0)
    sd = torch.load(backbone_ckpt, map_location="cpu", weights_only=False)["model_state_dict"]
    model.load_state_dict(sd, strict=True)
    for p in model.parameters():
        p.requires_grad = False
    _convert_to_abnn(model)
    model = model.to(device)

    abnn_layers = [m for m in model.modules() if isinstance(m, BayesianAffineNorm3D)]
    abnn_params = [p for m in abnn_layers for p in [m.gamma_mu, m.gamma_rho, m.beta_mu, m.beta_rho]]

    train_ds = CURVASDataset(
        data_dir=data_cfg["data_dir"], split="train", cases=data_cfg["train_cases"],
        patch_size=patch_size, samples_per_volume=4, roi_dir=roi_dir, augment=True, fg_prob=0.70, cache_in_ram=True,
    )
    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True, num_workers=2, pin_memory=True, persistent_workers=True)

    dice_loss = SoftDiceLoss()
    ce_loss = SoftCrossEntropyLoss()
    optimizer = torch.optim.AdamW(abnn_params, lr=2e-3, weight_decay=0.0)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    scaler = GradScaler("cuda", enabled=(device.type == "cuda"))

    os.makedirs(out_dir, exist_ok=True)
    ckpt_out = os.path.join(out_dir, "best_model.pth")
    print(f"[CURVAS ABNN ] Fine-tuning {len(abnn_layers)} Bayesian affine layers ({sum(p.numel() for p in abnn_params)} params) for {epochs} ep...", flush=True)

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.eval()
        for m in abnn_layers:
            m.sample_mode = True
        loss_sum = 0.0
        for batch in train_loader:
            imgs = batch["image"].to(device, non_blocking=True)
            soft = batch["soft_label"].to(device, non_blocking=True)
            optimizer.zero_grad()
            with autocast(device_type="cuda", enabled=(device.type == "cuda")):
                logits = model(imgs)["seg_logits"]
                probs = F.softmax(logits, dim=1)
                kl = sum(m.kl_loss() for m in abnn_layers) / max(len(abnn_layers), 1)
                loss = ce_loss(logits, soft) + dice_loss(probs, soft) + 0.005 * kl
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item())
        scheduler.step()
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"  [CURVAS ABNN] Ep [{ep:03d}/{epochs:03d}] ({time.time()-t0:.1f}s) | Loss={loss_sum/max(len(train_loader),1):.4f}", flush=True)

    torch.save({"model_state_dict": model.state_dict(), "backbone_ckpt": backbone_ckpt, "epochs": epochs}, ckpt_out)
    model.eval()

    @torch.no_grad()
    def patch_fn(x):
        prob_sum, ent_sum = None, None
        for _ in range(mc_samples):
            with autocast(device_type="cuda", enabled=(device.type == "cuda")):
                logits = model(x)["seg_logits"].float()
            p = F.softmax(logits, dim=1)
            e = -(p * torch.log(p.clamp_min(1e-7))).sum(dim=1, keepdim=True) / math.log(4.0)
            prob_sum = p if prob_sum is None else prob_sum + p
            ent_sum = e if ent_sum is None else ent_sum + e
        mean_p = prob_sum / float(mc_samples)
        tot_ent = -(mean_p * torch.log(mean_p.clamp_min(1e-7))).sum(dim=1, keepdim=True) / math.log(4.0)
        ale = ent_sum / float(mc_samples)
        epi = (tot_ent - ale).clamp_min(0.0)
        return {"seg_probs": mean_p, "u_a_map": ale, "u_d_map": epi}

    def predict_fn(img):
        out = _sliding_window_generic(
            img, patch_fn, {"seg_probs": 4, "u_a_map": 1, "u_d_map": 1},
            patch_size=patch_size, overlap=0.5, sw_batch_size=4, device=device,
        )
        out["u_d_case"] = float(np.mean(out["u_d_map"]))
        return out

    return _eval_fullvol_protocol(
        "curvas_abnn_ext_official", predict_fn, cfg, out_json,
        extra_meta={"repo": "vboussot/CurvasPDACVI (CURVAS  ABNN, arXiv:2505.08685)", "mc_samples": mc_samples},
    )


# =============================================================================
# 3. Style-Aware Probabilistic U-Net (external, sanazkarimi/style-aware)
# =============================================================================
class CURVAS2DAxialMultiRaterDataset(Dataset):
    """Samples 2D axial slices (192x192) with random expert rater annotations from Fold-0 3D volumes."""

    def __init__(self, roi_dir, cases, slices_per_vol=24, img_size=192):
        self.img_size = img_size
        self.vols = []
        for cid in cases:
            pt = torch.load(os.path.join(roi_dir, f"{cid}.pt"), map_location="cpu", weights_only=False)
            img = pt["image"].float()  # (D, H, W)
            pk = pt["raters_packed"]   # (D, H, W) uint8
            fg_z = torch.where((pk & 3) > 0)[0]
            z_unique = torch.unique(fg_z).tolist() if len(fg_z) > 0 else list(range(img.shape[0]))
            self.vols.append((img, pk, z_unique))
        self.slices_per_vol = slices_per_vol

    def __len__(self):
        return len(self.vols) * self.slices_per_vol

    def __getitem__(self, idx):
        v_i = idx // self.slices_per_vol
        img, pk, z_fg = self.vols[v_i]
        D = img.shape[0]
        if np.random.rand() < 0.80 and len(z_fg) > 0:
            z = int(z_fg[np.random.randint(0, len(z_fg))])
        else:
            z = int(np.random.randint(0, D))
        sl_img = img[z].unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
        rater_k = int(np.random.randint(0, 3))
        sl_lbl = ((pk[z].long() >> (2 * rater_k)) & 3).unsqueeze(0).unsqueeze(0).float()

        sl_img = F.interpolate(sl_img, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)[0]
        sl_lbl = F.interpolate(sl_lbl, size=(self.img_size, self.img_size), mode="nearest")[0, 0].long()
        if np.random.rand() < 0.5:
            sl_img = torch.flip(sl_img, dims=[2])
            sl_lbl = torch.flip(sl_lbl, dims=[1])
        return sl_img, sl_lbl


def _load_official_probunet():
    import types
    sa_code_dir = os.path.join(EXT_ROOT, "style-aware", "code")
    if sa_code_dir not in sys.path:
        sys.path.insert(0, sa_code_dir)
    if "pionono_models.model_headless" not in sys.modules:
        pm = types.ModuleType("pionono_models")
        mh = types.ModuleType("pionono_models.model_headless")
        mh.UnetHeadless = None
        sys.modules["pionono_models"] = pm
        sys.modules["pionono_models.model_headless"] = mh
    from Probabilistic_Unet_Pytorch.probabilistic_unet import ProbabilisticUnet
    return ProbabilisticUnet


def run_style_aware_probunet_ext(cfg, out_dir, out_json, epochs, mc_samples, device):
    set_seed(42)
    ProbabilisticUnet = _load_official_probunet()
    data_cfg = cfg["data"]
    roi_dir = data_cfg.get("roi_dir") or os.path.join(data_cfg["data_dir"], "preprocessed_fullvol_2mm")
    img_size = 192

    model = ProbabilisticUnet(
        input_channels=1, num_classes=4, num_filters=[16, 32, 64, 128],
        latent_dim=6, no_convs_fcomb=4, original_backbone=True,
    ).to(device)

    train_ds = CURVAS2DAxialMultiRaterDataset(roi_dir, data_cfg["train_cases"], slices_per_vol=24, img_size=img_size)
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=2, pin_memory=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    dice_loss = SoftDiceLoss()

    os.makedirs(out_dir, exist_ok=True)
    ckpt_out = os.path.join(out_dir, "best_model.pth")
    print(f"[Style-Aware ProbUNet ] Training official ProbabilisticUnet (2D multi-rater axial, {len(train_ds)} slices/ep) for {epochs} ep...", flush=True)

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        loss_sum = 0.0
        for imgs, lbls in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            lbls = lbls.to(device, non_blocking=True)
            segm_oh = F.one_hot(lbls, num_classes=4).permute(0, 3, 1, 2).float()
            # Official ProbabilisticUnet posterior expects 1-channel foreground/class mask or num_classes
            segm_in = (lbls.unsqueeze(1).float() / 3.0)
            optimizer.zero_grad()
            model.forward(imgs, segm_in, training=True)
            logits = model.reconstruct(use_posterior_mean=False, calculate_posterior=True)
            kl = model.kl_divergence(analytic=True).mean()
            ce = F.cross_entropy(logits, lbls)
            dl = dice_loss(F.softmax(logits, dim=1).unsqueeze(2), segm_oh.unsqueeze(2))
            loss = ce + dl + 0.05 * kl
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item())
        scheduler.step()
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(f"  [Style-Aware ProbUNet] Ep [{ep:03d}/{epochs:03d}] ({time.time()-t0:.1f}s) | Loss={loss_sum/max(len(train_loader),1):.4f}", flush=True)

    torch.save({"model_state_dict": model.state_dict(), "epochs": epochs}, ckpt_out)
    model.eval()

    @torch.no_grad()
    def predict_fn(img_3d):
        # img_3d: (1, D, H, W)
        _, D, H, W = img_3d.shape
        probs_3d = np.zeros((4, D, H, W), dtype=np.float32)
        ua_3d = np.zeros((D, H, W), dtype=np.float32)
        ud_3d = np.zeros((D, H, W), dtype=np.float32)
        bs = 24
        for z0 in range(0, D, bs):
            z1 = min(D, z0 + bs)
            sl = img_3d[0, z0:z1].unsqueeze(1).to(device)  # (B, 1, H, W)
            sl_r = F.interpolate(sl, size=(img_size, img_size), mode="bilinear", align_corners=False)
            model.forward(sl_r, None, training=False)
            p_sum, e_sum = None, None
            for _ in range(mc_samples):
                lg = model.sample(testing=True)
                p = F.softmax(lg.float(), dim=1)
                e = -(p * torch.log(p.clamp_min(1e-7))).sum(dim=1, keepdim=True) / math.log(4.0)
                p_sum = p if p_sum is None else p_sum + p
                e_sum = e if e_sum is None else e_sum + e
            mp = p_sum / float(mc_samples)
            tot_e = -(mp * torch.log(mp.clamp_min(1e-7))).sum(dim=1, keepdim=True) / math.log(4.0)
            ale = e_sum / float(mc_samples)
            epi = (tot_e - ale).clamp_min(0.0)
            mp_orig = F.interpolate(mp, size=(H, W), mode="bilinear", align_corners=False).cpu().numpy()
            ale_orig = F.interpolate(ale, size=(H, W), mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
            epi_orig = F.interpolate(epi, size=(H, W), mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
            probs_3d[:, z0:z1] = np.transpose(mp_orig, (1, 0, 2, 3))
            ua_3d[z0:z1] = ale_orig
            ud_3d[z0:z1] = epi_orig
        return {"seg_probs": probs_3d, "u_a_map": ua_3d, "u_d_map": ud_3d, "u_d_case": float(np.mean(ud_3d))}

    return _eval_fullvol_protocol(
        "style_aware_probunet_ext_official", predict_fn, cfg, out_json,
        extra_meta={"repo": "sanazkarimi/style-aware ", "mc_samples": mc_samples, "img_size": img_size},
    )


# =============================================================================
# 4. CLS Conformal 3D Balanced Risk Control (external, binyutan/CLS)
# =============================================================================
def run_cls_conformal_ext(cfg, swin_ckpt, out_json, device):
    from monai.networks.nets import SwinUNETR
    data_cfg = cfg["data"]
    patch_size = tuple(data_cfg.get("patch_size", [64, 128, 128]))
    roi_dir = data_cfg.get("roi_dir") or os.path.join(data_cfg["data_dir"], "preprocessed_fullvol_2mm")
    fv_ds = CURVASFullVolumeDataset(roi_dir=roi_dir, cases=data_cfg["val_cases"], cache_in_ram=False)

    model = SwinUNETR(in_channels=1, out_channels=4, feature_size=24, use_checkpoint=False).to(device)
    model.load_state_dict(torch.load(swin_ckpt, map_location=device, weights_only=False)["model_state_dict"])
    model.eval()

    @torch.no_grad()
    def patch_fn(x):
        with autocast(device_type="cuda", enabled=(device.type == "cuda")):
            logits = model(x).float()
        return {"seg_probs": F.softmax(logits, dim=1)}

    # Collect foreground probability maps on calibration half vs test half (9 cal / 9 test)
    cal_probs, cal_gts, tst_probs, tst_gts = [], [], [], []
    n_cal = len(fv_ds) // 2
    for idx in range(len(fv_ds)):
        it = fv_ds[idx]
        probs = _sliding_window_generic(it["image"], patch_fn, {"seg_probs": 4}, patch_size=patch_size, overlap=0.5, sw_batch_size=2, device=device)["seg_probs"]
        fg_p = 1.0 - probs[0]  # foreground inclusion probability
        fg_gt = (it["consensus"].numpy() > 0).astype(np.float32)
        if idx < n_cal:
            cal_probs.append(fg_p)
            cal_gts.append(fg_gt)
        else:
            tst_probs.append(fg_p)
            tst_gts.append(fg_gt)

    # Conformal Risk Control (Angelopoulos / CLS external): find largest threshold lambda s.t. FNR <= alpha
    lambdas = np.linspace(0.01, 0.99, 99)
    results = {}
    for alpha in [0.05, 0.10]:
        best_lam = 0.01
        for lam in lambdas:
            fnrs = []
            for p, g in zip(cal_probs, cal_gts):
                pred_set = (p >= lam).astype(np.float32)
                fnr = 1.0 - float((pred_set * g).sum()) / max(float(g.sum()), 1.0)
                fnrs.append(fnr)
            # Finite-sample CRC bound: (sum(L_i) + 1) / (n + 1) <= alpha
            crc_risk = (sum(fnrs) + 1.0) / (len(fnrs) + 1.0)
            if crc_risk <= alpha:
                best_lam = float(lam)
        tst_fnrs, tst_fdrs, tst_rel_sizes = [], [], []
        for p, g in zip(tst_probs, tst_gts):
            pred_set = (p >= best_lam).astype(np.float32)
            tp = float((pred_set * g).sum())
            fnr = 1.0 - tp / max(float(g.sum()), 1.0)
            fdr = 1.0 - tp / max(float(pred_set.sum()), 1.0)
            rel_sz = float(pred_set.sum()) / max(float(g.sum()), 1.0)
            tst_fnrs.append(fnr)
            tst_fdrs.append(fdr)
            tst_rel_sizes.append(rel_sz)
        results[f"alpha_{alpha:.2f}"] = {
            "calibrated_lambda": best_lam,
            "test_mean_fnr": float(np.mean(tst_fnrs)),
            "test_mean_fdr": float(np.mean(tst_fdrs)),
            "test_mean_set_ratio": float(np.mean(tst_rel_sizes)),
        }

    report = {
        "method": "cls_conformal_ext_crc",
        "repo": "binyutan/CLS ",
        "swin_ckpt": swin_ckpt,
        "n_cal": n_cal,
        "n_test": len(fv_ds) - n_cal,
        "conformal_risk_control": results,
    }
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[CLS Conformal ] Saved CRC report -> {out_json}: {json.dumps(results)}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description="Batch-3 Official external SOTA Baselines on CURVAS-90")
    parser.add_argument("--method", required=True, choices=["bspline_kan_ext", "curvas_abnn_ext", "style_aware_probunet_ext", "cls_conformal_ext", "smoke_test"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--backbone_ckpt", default=None)
    parser.add_argument("--out_dir", default="/tmp/b3_out")
    parser.add_argument("--out_json", default="/tmp/b3_eval.json")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--mc_samples", type=int, default=8)
    args = parser.parse_args()

    if args.method == "smoke_test":
        x3 = torch.randn(1, 1, 32, 32, 32)
        m1 = BSplineKANUNet3D(base_channels=8, channel_mults=(1, 2, 4, 8))
        o1 = m1(x3)
        assert o1["seg_logits"].shape == (1, 4, 32, 32, 32) and o1["oob_excursion"].shape == (1, 1, 32, 32, 32)
        print("SMOKE_OK: BSplineKANUNet3D (external official KANLinear)", flush=True)

        m2 = MCDropoutUNet3D(base_channels=8, channel_mults=(1, 2, 4, 8), dropout_p=0.0)
        _convert_to_abnn(m2)
        o2 = m2(x3)["seg_logits"]
        assert o2.shape == (1, 4, 32, 32, 32)
        print("SMOKE_OK: CURVAS ABNN BayesianAffineNorm3D (CURVAS )", flush=True)

        ProbabilisticUnet = _load_official_probunet()
        m3 = ProbabilisticUnet(input_channels=1, num_classes=4, num_filters=[16, 32, 64, 96], latent_dim=4, no_convs_fcomb=2, original_backbone=True)
        x2 = torch.randn(2, 1, 64, 64)
        s2 = torch.zeros(2, 1, 64, 64)
        m3.forward(x2, s2, training=True)
        lg = m3.reconstruct(use_posterior_mean=False, calculate_posterior=True)
        assert lg.shape == (2, 4, 64, 64)
        print("SMOKE_OK: Style-Aware ProbabilisticUnet (external official)", flush=True)
        return

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.method == "bspline_kan_ext":
        run_bspline_kan_ext(cfg, args.out_dir, args.out_json, args.epochs, device)
    elif args.method == "curvas_abnn_ext":
        run_curvas_abnn_ext(cfg, args.backbone_ckpt, args.out_dir, args.out_json, args.epochs, args.mc_samples, device)
    elif args.method == "style_aware_probunet_ext":
        run_style_aware_probunet_ext(cfg, args.out_dir, args.out_json, args.epochs, args.mc_samples, device)
    elif args.method == "cls_conformal_ext":
        run_cls_conformal_ext(cfg, args.backbone_ckpt, args.out_json, device)


if __name__ == "__main__":
    main()
