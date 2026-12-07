"""
DUAL-Seg Architecture (v2.1 Disentangled Hybrid Mahalanobis-Residual):
Disentangling Annotation Ambiguity (U_A) and Domain Shift (U_D)
for Reliable Multi-Organ Medical Image Segmentation.

Key v2.1 upgrades:
- Gradient isolation (stop-grad) for uncertainty heads so auxiliary uncertainty
  supervision never degrades primary segmentation Dice.
- Directional AppearanceDescriptor3D (10 channels): captures HU intensity, local mean/std,
  high-freq residual, local & global spatial bias fields, separate (dz, dy, dx) gradients,
  and Z-vs-XY anisotropy ratio (detects thick-slice/anisotropic Z-blur & smooth bias fields).
- Hybrid Mahalanobis-Residual U_D Head: feeds standardized multi-scale deviations against
  clean EMA RunningFeatureStats AND adds a strictly positive-slope residual skip from
  non-parametric multi-scale deviation energy, ensuring monotonic response to unseen shifts.
- Backward compatible with both `legacy` (v1) and `app_channels=6` (v2.0) checkpoints.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple


class ConvBlock3D(nn.Module):
    """Residual 3D Convolutional Block with InstanceNorm and LeakyReLU."""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm3d(out_channels, affine=True)
        self.act1 = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm3d(out_channels, affine=True)
        self.act2 = nn.LeakyReLU(negative_slope=0.01, inplace=True)

        self.residual = nn.Identity()
        if in_channels != out_channels:
            self.residual = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.InstanceNorm3d(out_channels, affine=True),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.residual(x)
        out = self.act1(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        out = self.act2(out + res)
        return out


class RunningFeatureStats(nn.Module):
    """Tracks per-channel EMA mean and variance on clean in-domain 3D feature maps."""
    def __init__(self, num_channels: int, momentum: float = 0.05, eps: float = 1e-4):
        super().__init__()
        self.momentum = momentum
        self.eps = eps
        self.register_buffer("running_mean", torch.zeros(1, num_channels, 1, 1, 1))
        self.register_buffer("running_var", torch.ones(1, num_channels, 1, 1, 1))
        self.register_buffer("initialized", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def update(self, feat: torch.Tensor) -> None:
        feat_fp32 = feat.detach().float()
        batch_mean = feat_fp32.mean(dim=(0, 2, 3, 4), keepdim=True)
        batch_var = feat_fp32.var(dim=(0, 2, 3, 4), unbiased=False, keepdim=True).clamp(min=self.eps)
        if not bool(self.initialized.item()):
            self.running_mean.copy_(batch_mean)
            self.running_var.copy_(batch_var)
            self.initialized.fill_(True)
        else:
            m = self.momentum
            self.running_mean.mul_(1.0 - m).add_(batch_mean, alpha=m)
            self.running_var.mul_(1.0 - m).add_(batch_var, alpha=m)

    def standardized_deviation(self, feat: torch.Tensor) -> torch.Tensor:
        """Returns clamped absolute z-score per channel: |f - mu| / sqrt(var + eps)."""
        feat_fp32 = feat.detach().float()
        std = torch.sqrt(self.running_var + self.eps)
        z = torch.abs(feat_fp32 - self.running_mean) / std
        return torch.clamp(z, 0.0, 10.0).to(feat.dtype)

    def signed_deviation(self, feat: torch.Tensor) -> torch.Tensor:
        """Returns clamped signed z-score per channel: (f - mu) / sqrt(var + eps) in [-10, 10]."""
        feat_fp32 = feat.detach().float()
        std = torch.sqrt(self.running_var + self.eps)
        z = (feat_fp32 - self.running_mean) / std
        return torch.clamp(z, -10.0, 10.0).to(feat.dtype)


class AppearanceDescriptor3D(nn.Module):
    """
    Pre-InstanceNorm local & directional appearance descriptor capturing:
    - HU/intensity shifts, noise variance, high-frequency distortion
    - Local and patch-relative spatial bias fields (smooth shading)
    - Separate directional (dz, dy, dx) gradients & Z-vs-XY anisotropy ratio
    """
    def __init__(self, out_channels: int = 10):
        super().__init__()
        self.out_channels = out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        local_mean = F.avg_pool3d(x_f, kernel_size=5, stride=1, padding=2)
        local_sq_mean = F.avg_pool3d(x_f * x_f, kernel_size=5, stride=1, padding=2)
        local_std = torch.sqrt(torch.clamp(local_sq_mean - local_mean * local_mean, min=1e-6))
        high_freq = torch.abs(x_f - local_mean)

        coarse_mean = F.avg_pool3d(x_f, kernel_size=11, stride=1, padding=5)
        low_freq_bias = local_mean - coarse_mean

        dz = F.pad(torch.abs(x_f[:, :, 1:, :, :] - x_f[:, :, :-1, :, :]), (0, 0, 0, 0, 0, 1))
        dy = F.pad(torch.abs(x_f[:, :, :, 1:, :] - x_f[:, :, :, :-1, :]), (0, 0, 0, 1, 0, 0))
        dx = F.pad(torch.abs(x_f[:, :, :, :, 1:] - x_f[:, :, :, :, :-1]), (0, 1, 0, 0, 0, 0))

        if self.out_channels == 6:
            grad_mag = (dz + dy + dx) / 3.0
            desc = torch.cat([x_f, local_mean, local_std, high_freq, low_freq_bias, grad_mag], dim=1)
        else:
            patch_mean = x_f.mean(dim=(2, 3, 4), keepdim=True)
            global_rel_bias = local_mean - patch_mean
            aniso_ratio = torch.clamp(dz / (0.5 * (dy + dx) + 1e-2), 0.0, 4.0)
            desc = torch.cat(
                [x_f, local_mean, local_std, high_freq, low_freq_bias, global_rel_bias, dz, dy, dx, aniso_ratio],
                dim=1,
            )
        return desc.to(x.dtype)


class BottleneckTransformer3D(nn.Module):
    """
    Lightweight 3D Bottleneck Multi-Head Self-Attention block with 2x2x2 spatial pooling.
    Captures global abdominal anatomical context (preventing distant false positives on
    resected/asymmetric organs) while remaining spatial-size-agnostic and VRAM-light.
    """
    def __init__(self, channels: int, num_heads: int = 8, num_layers: int = 2, mlp_ratio: float = 2.0):
        super().__init__()
        self.pool = nn.AvgPool3d(kernel_size=2, stride=2)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=channels,
            nhead=num_heads,
            dim_feedforward=int(channels * mlp_ratio),
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm_out = nn.LayerNorm(channels)
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1, 1))

    @staticmethod
    def _build_3d_sincos_pos(D: int, H: int, W: int, C: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        c_part = C // 6
        z = torch.linspace(-1.0, 1.0, D, device=device, dtype=torch.float32)
        y = torch.linspace(-1.0, 1.0, H, device=device, dtype=torch.float32)
        x = torch.linspace(-1.0, 1.0, W, device=device, dtype=torch.float32)
        zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
        freqs = torch.exp(torch.linspace(0.0, -3.0, max(c_part, 1), device=device, dtype=torch.float32))
        emb = []
        for coord in (zz, yy, xx):
            ang = coord.reshape(-1, 1) * freqs.unsqueeze(0) * 3.14159265
            emb.extend([torch.sin(ang), torch.cos(ang)])
        pos = torch.cat(emb, dim=1)
        if pos.shape[1] < C:
            pos = F.pad(pos, (0, C - pos.shape[1]))
        else:
            pos = pos[:, :C]
        return pos.unsqueeze(0).to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, D, H, W = x.shape
        if D >= 2 and H >= 2 and W >= 2:
            pooled = self.pool(x)
        else:
            pooled = x
        _, _, pD, pH, pW = pooled.shape
        tokens = pooled.flatten(2).transpose(1, 2)  # (B, N, C)
        pos = self._build_3d_sincos_pos(pD, pH, pW, C, x.device, tokens.dtype)
        out = self.norm_out(self.encoder(tokens + pos))
        out = out.transpose(1, 2).reshape(B, C, pD, pH, pW)
        if (pD, pH, pW) != (D, H, W):
            out = F.interpolate(out, size=(D, H, W), mode="trilinear", align_corners=False)
        return x + self.gamma * out


class DUALSeg(nn.Module):
    """
    DUAL-Seg: Disentangled Uncertainty and Anatomy-aware Learning for Segmentation.
    """
    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 4,
        base_channels: int = 24,
        channel_mults: Tuple[int, ...] = (1, 2, 4, 8),
        disentangle_mode: str = "v2",
        detach_uncertainty_heads: bool = True,
        app_channels: int = 10,
        use_energy_residual: bool = True,
        use_signed_app: bool = False,
        use_bottleneck_attn: bool = False,
        use_deep_supervision: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.disentangle_mode = disentangle_mode
        self.detach_uncertainty_heads = detach_uncertainty_heads
        self.app_channels = app_channels
        self.use_energy_residual = use_energy_residual and (app_channels == 10)
        self.use_signed_app = use_signed_app and (app_channels == 10)
        self.use_bottleneck_attn = use_bottleneck_attn
        self.use_deep_supervision = use_deep_supervision

        channels = [base_channels * m for m in channel_mults]
        self.channels = channels
        self.enc0 = ConvBlock3D(in_channels, channels[0])
        self.down0 = nn.MaxPool3d(2)

        self.enc1 = ConvBlock3D(channels[0], channels[1])
        self.down1 = nn.MaxPool3d(2)

        self.enc2 = ConvBlock3D(channels[1], channels[2])
        self.down2 = nn.MaxPool3d(2)

        self.bottleneck = ConvBlock3D(channels[2], channels[3])
        self.bn_attn = BottleneckTransformer3D(channels[3], num_heads=8, num_layers=2) if use_bottleneck_attn else None

        self.up2 = nn.ConvTranspose3d(channels[3], channels[2], kernel_size=2, stride=2)
        self.dec2 = ConvBlock3D(channels[2] * 2, channels[2])

        self.up1 = nn.ConvTranspose3d(channels[2], channels[1], kernel_size=2, stride=2)
        self.dec1 = ConvBlock3D(channels[1] * 2, channels[1])

        self.up0 = nn.ConvTranspose3d(channels[1], channels[0], kernel_size=2, stride=2)
        self.dec0 = ConvBlock3D(channels[0] * 2, channels[0])

        self.seg_head = nn.Conv3d(channels[0], num_classes, kernel_size=1)
        if use_deep_supervision:
            self.ds_head1 = nn.Conv3d(channels[1], num_classes, kernel_size=1)
            self.ds_head2 = nn.Conv3d(channels[2], num_classes, kernel_size=1)
        else:
            self.ds_head1 = None
            self.ds_head2 = None

        if disentangle_mode == "legacy":
            self.ua_head = nn.Sequential(
                nn.Conv3d(channels[0], channels[0] // 2, kernel_size=3, padding=1),
                nn.LeakyReLU(0.01, inplace=True),
                nn.Conv3d(channels[0] // 2, 1, kernel_size=1),
            )
            self.ud_dense_head = nn.Sequential(
                nn.Conv3d(channels[0], channels[0] // 2, kernel_size=3, padding=1),
                nn.LeakyReLU(0.01, inplace=True),
                nn.Conv3d(channels[0] // 2, 1, kernel_size=1),
            )
            self.global_pool = nn.AdaptiveAvgPool3d(1)
            self.ud_case_head = nn.Sequential(
                nn.Linear(channels[3], 64),
                nn.LeakyReLU(0.01, inplace=True),
                nn.Linear(64, 1),
                nn.Sigmoid(),
            )
        else:
            ua_in_ch = channels[0] + num_classes + 1
            self.ua_head = nn.Sequential(
                nn.Conv3d(ua_in_ch, channels[0], kernel_size=3, padding=1),
                nn.InstanceNorm3d(channels[0], affine=True),
                nn.LeakyReLU(0.01, inplace=True),
                nn.Conv3d(channels[0], channels[0] // 2, kernel_size=3, padding=1),
                nn.LeakyReLU(0.01, inplace=True),
                nn.Conv3d(channels[0] // 2, 1, kernel_size=1),
            )

            self.appearance_desc = AppearanceDescriptor3D(out_channels=app_channels)
            self.app_stats = RunningFeatureStats(app_channels)
            self.pre_conv_stats = RunningFeatureStats(channels[0])
            self.enc1_stats = RunningFeatureStats(channels[1])
            self.enc2_stats = RunningFeatureStats(channels[2])
            self.bn_stats = RunningFeatureStats(channels[3])

            if app_channels == 6:
                # Exact v2.0 layout for loading exp6 v2.0 checkpoints cleanly
                ud_in_ch = 6 + 6 + 4 + channels[0]
            elif self.use_signed_app:
                # v2.2 layout: both |f - mu|/std and signed (f - mu)/std so blur-induced gradient drops
                # are cleanly separated from noise-induced gradient increases
                ud_in_ch = 2 * app_channels + 4 + channels[0]
            else:
                # v2.1 layout: standardized non-negative deviations only (prevents clean-appearance overfit)
                ud_in_ch = app_channels + 4 + channels[0]

            self.ud_dense_head = nn.Sequential(
                nn.Conv3d(ud_in_ch, channels[0], kernel_size=3, padding=1),
                nn.LeakyReLU(0.01, inplace=True),
                nn.Conv3d(channels[0], channels[0] // 2, kernel_size=3, padding=1),
                nn.LeakyReLU(0.01, inplace=True),
                nn.Conv3d(channels[0] // 2, 1, kernel_size=1),
            )

            app_case_ch = (2 * app_channels) if self.use_signed_app else app_channels
            case_in_dim = 2 * (app_case_ch + channels[0] + channels[1] + channels[2] + channels[3])
            self.ud_case_head = nn.Sequential(
                nn.Linear(case_in_dim, 64),
                nn.LeakyReLU(0.01, inplace=True),
                nn.Linear(64, 1),
            )

            if self.use_energy_residual:
                # Strictly positive-slope Mahalanobis-energy residual guarantees monotonic unseen-OOD response
                self.ud_energy_scale = nn.Parameter(torch.tensor(0.8))
                self.ud_energy_bias = nn.Parameter(torch.tensor(1.0))
                self.ud_case_energy_scale = nn.Parameter(torch.tensor(0.8))
                self.ud_case_energy_bias = nn.Parameter(torch.tensor(1.0))

    @staticmethod
    def _pool_mean_std(t: torch.Tensor) -> torch.Tensor:
        t_f = t.float()
        mean = t_f.mean(dim=(2, 3, 4))
        std = t_f.std(dim=(2, 3, 4), unbiased=False)
        return torch.cat([mean, std], dim=1).to(t.dtype)

    def freeze_backbone(self) -> None:
        """Freezes encoder, decoder, and seg_head for Stage-2 uncertainty head fine-tuning."""
        backbone_modules = [
            self.enc0, self.down0, self.enc1, self.down1, self.enc2, self.down2,
            self.bottleneck, self.up2, self.dec2, self.up1, self.dec1, self.up0,
            self.dec0, self.seg_head,
        ]
        if self.bn_attn is not None:
            backbone_modules.append(self.bn_attn)
        if self.ds_head1 is not None:
            backbone_modules.extend([self.ds_head1, self.ds_head2])
        for mod in backbone_modules:
            mod.eval()
            for p in mod.parameters():
                p.requires_grad = False

    def uncertainty_head_parameters(self):
        params = list(self.ua_head.parameters()) + list(self.ud_dense_head.parameters()) + list(self.ud_case_head.parameters())
        if self.use_energy_residual:
            params += [self.ud_energy_scale, self.ud_energy_bias, self.ud_case_energy_scale, self.ud_case_energy_bias]
        return params

    def forward(
        self,
        x: torch.Tensor,
        update_domain_stats: bool = False,
        no_grad_backbone: bool = False,
    ) -> Dict[str, torch.Tensor]:
        ctx = torch.no_grad() if no_grad_backbone else torch.enable_grad()
        with ctx:
            pre_conv0 = self.enc0.conv1(x)
            e0 = self.enc0(x)
            d0 = self.down0(e0)

            e1 = self.enc1(d0)
            d1 = self.down1(e1)

            e2 = self.enc2(d1)
            d2 = self.down2(e2)

            bn = self.bottleneck(d2)
            if self.bn_attn is not None:
                bn = self.bn_attn(bn)

            u2 = self.up2(bn)
            cat2 = torch.cat([u2, e2], dim=1)
            dec2_out = self.dec2(cat2)

            u1 = self.up1(dec2_out)
            cat1 = torch.cat([u1, e1], dim=1)
            dec1_out = self.dec1(cat1)

            u0 = self.up0(dec1_out)
            cat0 = torch.cat([u0, e0], dim=1)
            dec0_out = self.dec0(cat0)

            seg_logits = self.seg_head(dec0_out)

        if self.disentangle_mode == "legacy":
            feat_flat = self.global_pool(bn).view(bn.size(0), -1)
            u_d_case = self.ud_case_head(feat_flat)
            u_a_logits = self.ua_head(dec0_out)
            u_d_logits = self.ud_dense_head(dec0_out)
            return {
                "seg_logits": seg_logits,
                "u_a_logits": u_a_logits,
                "u_d_logits": u_d_logits,
                "u_d_case_logits": torch.logit(u_d_case.clamp(1e-5, 1.0 - 1e-5)),
                "u_a_map": torch.sigmoid(u_a_logits),
                "u_d_map": torch.sigmoid(u_d_logits),
                "u_d_case": u_d_case,
                "features": dec0_out,
            }

        # 1) U_A Branch
        dec_feat = dec0_out.detach() if self.detach_uncertainty_heads else dec0_out
        probs_det = F.softmax(seg_logits.detach().float(), dim=1)
        pred_ent = -torch.sum(probs_det * torch.log(probs_det.clamp(min=1e-7)), dim=1, keepdim=True)
        pred_ent = (pred_ent / float(torch.log(torch.tensor(float(self.num_classes))))).to(dec_feat.dtype)
        ua_in = torch.cat([dec_feat, probs_det.to(dec_feat.dtype), pred_ent], dim=1)
        u_a_logits = self.ua_head(ua_in)

        # 2) U_D Branch
        app_desc = self.appearance_desc(x.detach())

        if update_domain_stats:
            self.app_stats.update(app_desc)
            self.pre_conv_stats.update(pre_conv0)
            self.enc1_stats.update(e1)
            self.enc2_stats.update(e2)
            self.bn_stats.update(bn)

        app_z = self.app_stats.standardized_deviation(app_desc)
        app_signed_z = self.app_stats.signed_deviation(app_desc) if self.use_signed_app else None
        pre_z = self.pre_conv_stats.standardized_deviation(pre_conv0)
        enc1_z = self.enc1_stats.standardized_deviation(e1)
        enc2_z = self.enc2_stats.standardized_deviation(e2)
        bn_z = self.bn_stats.standardized_deviation(bn)

        spatial_size = x.shape[2:]
        e0_energy = pre_z.mean(dim=1, keepdim=True)
        e1_energy = F.interpolate(enc1_z.mean(dim=1, keepdim=True), size=spatial_size, mode="trilinear", align_corners=False)
        e2_energy = F.interpolate(enc2_z.mean(dim=1, keepdim=True), size=spatial_size, mode="trilinear", align_corners=False)
        bn_energy = F.interpolate(bn_z.mean(dim=1, keepdim=True), size=spatial_size, mode="trilinear", align_corners=False)

        # Non-parametric multi-scale deviation energy (weights directional appearance + encoder features)
        ud_feat_energy = (
            0.35 * app_z.mean(dim=1, keepdim=True)
            + 0.15 * e0_energy
            + 0.15 * e1_energy
            + 0.15 * e2_energy
            + 0.20 * bn_energy
        )
        if self.use_signed_app and app_signed_z is not None:
            # Explicit blur/thick-slice energy from negative z-drop on [high_freq(3), dz(6), aniso_ratio(9)]
            blur_drop = F.relu(-app_signed_z[:, [3, 6, 9]]).mean(dim=1, keepdim=True)
            ud_feat_energy = ud_feat_energy + 0.15 * blur_drop

        if self.app_channels == 6:
            ud_in = torch.cat([app_z, app_desc, e0_energy, e1_energy, e2_energy, bn_energy, pre_z], dim=1)
        elif self.use_signed_app and app_signed_z is not None:
            ud_in = torch.cat([app_z, app_signed_z, e0_energy, e1_energy, e2_energy, bn_energy, pre_z], dim=1)
        else:
            ud_in = torch.cat([app_z, e0_energy, e1_energy, e2_energy, bn_energy, pre_z], dim=1)

        u_d_logits = self.ud_dense_head(ud_in)
        if self.use_energy_residual:
            scale = F.softplus(self.ud_energy_scale).to(u_d_logits.dtype)
            bias = self.ud_energy_bias.to(u_d_logits.dtype)
            u_d_logits = u_d_logits + scale * (ud_feat_energy - bias)

        case_parts = [self._pool_mean_std(app_z)]
        if self.use_signed_app and app_signed_z is not None:
            case_parts.append(self._pool_mean_std(app_signed_z))
        case_parts.extend([
            self._pool_mean_std(pre_z),
            self._pool_mean_std(enc1_z),
            self._pool_mean_std(enc2_z),
            self._pool_mean_std(bn_z),
        ])
        case_feat = torch.cat(case_parts, dim=1)
        u_d_case_logits = self.ud_case_head(case_feat)
        if self.use_energy_residual:
            c_scale = F.softplus(self.ud_case_energy_scale).to(u_d_case_logits.dtype)
            c_bias = self.ud_case_energy_bias.to(u_d_case_logits.dtype)
            case_energy = ud_feat_energy.mean(dim=(2, 3, 4))
            u_d_case_logits = u_d_case_logits + c_scale * (case_energy - c_bias)

        u_d_case = torch.sigmoid(u_d_case_logits)

        res = {
            "seg_logits": seg_logits,
            "u_a_logits": u_a_logits,
            "u_d_logits": u_d_logits,
            "u_d_case_logits": u_d_case_logits,
            "u_a_map": torch.sigmoid(u_a_logits),
            "u_d_map": torch.sigmoid(u_d_logits),
            "u_d_case": u_d_case,
            "ud_feat_energy": ud_feat_energy,
            "features": dec0_out,
        }
        if self.training and self.use_deep_supervision and self.ds_head1 is not None and not no_grad_backbone:
            res["ds_logits_1"] = self.ds_head1(dec1_out)
            res["ds_logits_2"] = self.ds_head2(dec2_out)
        return res
