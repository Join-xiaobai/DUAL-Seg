"""
Same-Backbone External Uncertainty Baselines for DUAL-Seg 90-Case Benchmark:
1. MCDropoutUNet3D: 3D Residual U-Net with spatial Dropout3d + BALD / Expected Entropy decomposition.
2. EvidentialUNet3D + EvidentialSegLoss: Dirichlet Evidential 3D Segmentation (Vacuity vs Aleatoric).
3. DeepEnsembleWrapper: Multi-seed ensemble aggregating Expected Entropy (aleatoric) & JSD/MI (epistemic).

All baselines share the EXACT same ConvBlock3D encoder-decoder capacity (base_channels=24,
channel_mults=(1, 2, 4, 8)) as DUAL-Seg for strictly fair comparison.
"""

import math
from typing import Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.dual_seg import ConvBlock3D
from src.losses.disentangled_loss import SoftDiceLoss


def _normalized_entropy(probs: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Normalized Shannon entropy in [0, 1] over class dim=1."""
    k = probs.shape[1]
    ent = -torch.sum(probs * torch.log(probs.clamp(min=eps)), dim=1, keepdim=True)
    return ent / math.log(float(k))


class MCDropoutUNet3D(nn.Module):
    """Same-capacity 3D Residual U-Net with spatial Dropout3d for MC Dropout uncertainty."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 4,
        base_channels: int = 24,
        channel_mults: Tuple[int, ...] = (1, 2, 4, 8),
        dropout_p: float = 0.15,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.dropout_p = dropout_p
        ch = [base_channels * m for m in channel_mults]

        self.enc0 = ConvBlock3D(in_channels, ch[0])
        self.down0 = nn.MaxPool3d(2)
        self.enc1 = ConvBlock3D(ch[0], ch[1])
        self.down1 = nn.MaxPool3d(2)
        self.drop1 = nn.Dropout3d(p=dropout_p)
        self.enc2 = ConvBlock3D(ch[1], ch[2])
        self.down2 = nn.MaxPool3d(2)
        self.drop2 = nn.Dropout3d(p=dropout_p)
        self.bottleneck = ConvBlock3D(ch[2], ch[3])
        self.drop_bn = nn.Dropout3d(p=dropout_p)

        self.up2 = nn.ConvTranspose3d(ch[3], ch[2], kernel_size=2, stride=2)
        self.dec2 = ConvBlock3D(ch[2] * 2, ch[2])
        self.drop_d2 = nn.Dropout3d(p=dropout_p)
        self.up1 = nn.ConvTranspose3d(ch[2], ch[1], kernel_size=2, stride=2)
        self.dec1 = ConvBlock3D(ch[1] * 2, ch[1])
        self.drop_d1 = nn.Dropout3d(p=dropout_p)
        self.up0 = nn.ConvTranspose3d(ch[1], ch[0], kernel_size=2, stride=2)
        self.dec0 = ConvBlock3D(ch[0] * 2, ch[0])
        self.seg_head = nn.Conv3d(ch[0], num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        e0 = self.enc0(x)
        e1 = self.drop1(self.enc1(self.down0(e0)))
        e2 = self.drop2(self.enc2(self.down1(e1)))
        bn = self.drop_bn(self.bottleneck(self.down2(e2)))

        d2 = self.drop_d2(self.dec2(torch.cat([self.up2(bn), e2], dim=1)))
        d1 = self.drop_d1(self.dec1(torch.cat([self.up1(d2), e1], dim=1)))
        d0 = self.dec0(torch.cat([self.up0(d1), e0], dim=1))
        seg_logits = self.seg_head(d0)
        return {"seg_logits": seg_logits}

    def enable_mc_dropout(self) -> None:
        self.eval()
        for m in self.modules():
            if isinstance(m, nn.Dropout3d):
                m.train()

    @torch.no_grad()
    def predict_mc(self, x: torch.Tensor, num_samples: int = 10) -> Dict[str, torch.Tensor]:
        """
        Runs T stochastic MC Dropout passes and decomposes uncertainty into:
        - aleatoric (expected entropy): E_t[H(p_t)]
        - epistemic (BALD mutual information): H(E_t[p_t]) - E_t[H(p_t)]
        - total_entropy: H(E_t[p_t])
        """
        self.enable_mc_dropout()
        prob_sum = None
        ent_sum = None
        for _ in range(num_samples):
            logits = self.forward(x)["seg_logits"].float()
            probs = F.softmax(logits, dim=1)
            ent = _normalized_entropy(probs)
            prob_sum = probs if prob_sum is None else (prob_sum + probs)
            ent_sum = ent if ent_sum is None else (ent_sum + ent)

        mean_probs = prob_sum / float(num_samples)
        total_ent = _normalized_entropy(mean_probs)
        aleatoric = ent_sum / float(num_samples)
        epistemic = (total_ent - aleatoric).clamp(min=0.0)
        return {
            "seg_probs": mean_probs,
            "seg_logits": torch.log(mean_probs.clamp(min=1e-7)),
            "u_a_map": aleatoric,
            "u_d_map": epistemic,
            "total_entropy": total_ent,
            "u_d_case": epistemic.mean(dim=(2, 3, 4)),
        }


class EvidentialUNet3D(nn.Module):
    """
    Same-capacity 3D Residual U-Net with Dirichlet Evidential head (Sensoy et al. / TBraTS style):
    - alpha = Softplus(logits) + 1
    - expected probability p = alpha / S, S = sum(alpha)
    - epistemic vacuity u_d = K / S
    - aleatoric expected entropy u_a = H(p) - u_d proxy (or normalized entropy of Dirichlet mean)
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 4,
        base_channels: int = 24,
        channel_mults: Tuple[int, ...] = (1, 2, 4, 8),
    ):
        super().__init__()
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
        self.evidence_head = nn.Conv3d(ch[0], num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        e0 = self.enc0(x)
        e1 = self.enc1(self.down0(e0))
        e2 = self.enc2(self.down1(e1))
        bn = self.bottleneck(self.down2(e2))

        d2 = self.dec2(torch.cat([self.up2(bn), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        d0 = self.dec0(torch.cat([self.up0(d1), e0], dim=1))
        raw = self.evidence_head(d0).float()

        evidence = F.softplus(raw)
        alpha = evidence + 1.0
        strength = torch.sum(alpha, dim=1, keepdim=True)
        probs = alpha / strength

        vacuity = float(self.num_classes) / strength  # epistemic uncertainty in (0, 1]
        # Aleatoric expected entropy of categorical drawn from Dir(alpha):
        # E[H(p)] = -sum_c (alpha_c / S) * (digamma(alpha_c + 1) - digamma(S + 1))
        expected_ent = -torch.sum(
            probs * (torch.digamma(alpha + 1.0) - torch.digamma(strength + 1.0)),
            dim=1,
            keepdim=True,
        ) / math.log(float(self.num_classes))
        expected_ent = expected_ent.clamp(0.0, 1.0)

        return {
            "seg_logits": torch.log(probs.clamp(min=1e-7)),
            "seg_probs": probs,
            "alpha": alpha,
            "u_a_map": expected_ent,
            "u_d_map": vacuity,
            "u_d_case": vacuity.mean(dim=(2, 3, 4)),
        }


class EvidentialSegLoss(nn.Module):
    """Dirichlet Evidential Loss (expected MSE risk + annealed KL to uniform Dirichlet + Soft Dice)."""

    def __init__(self, kl_weight: float = 0.2, anneal_epochs: int = 20):
        super().__init__()
        self.kl_weight = kl_weight
        self.anneal_epochs = max(1, anneal_epochs)
        self.dice = SoftDiceLoss()

    @staticmethod
    def _kl_dirichlet(alpha: torch.Tensor) -> torch.Tensor:
        k = alpha.shape[1]
        ones = torch.ones_like(alpha)
        sum_a = torch.sum(alpha, dim=1, keepdim=True)
        sum_1 = torch.sum(ones, dim=1, keepdim=True)
        ln_b_a = torch.lgamma(sum_a) - torch.sum(torch.lgamma(alpha), dim=1, keepdim=True)
        ln_b_1 = torch.lgamma(sum_1) - torch.sum(torch.lgamma(ones), dim=1, keepdim=True)
        digamma_term = torch.sum(
            (alpha - ones) * (torch.digamma(alpha) - torch.digamma(sum_a)),
            dim=1,
            keepdim=True,
        )
        return (ln_b_a - ln_b_1 + digamma_term).mean()

    def forward(self, outputs: Dict[str, torch.Tensor], soft_target: torch.Tensor, epoch: int = 1) -> Dict[str, torch.Tensor]:
        alpha = outputs["alpha"]
        probs = outputs["seg_probs"]
        strength = torch.sum(alpha, dim=1, keepdim=True)

        # Expected squared error under Dir(alpha) against soft multi-rater target
        err = (soft_target - probs) ** 2
        var = probs * (1.0 - probs) / (strength + 1.0)
        loss_edl = torch.sum(err + var, dim=1).mean()

        # Remove non-misleading evidence before KL penalty
        alpha_tilde = soft_target + (1.0 - soft_target) * alpha
        anneal = min(1.0, float(epoch) / float(self.anneal_epochs))
        loss_kl = self._kl_dirichlet(alpha_tilde)
        loss_dice = self.dice(probs, soft_target)

        loss_total = loss_edl + self.kl_weight * anneal * loss_kl + loss_dice
        return {
            "loss_total": loss_total,
            "loss_edl": loss_edl,
            "loss_kl": loss_kl,
            "loss_dice": loss_dice,
        }


@torch.no_grad()
def aggregate_deep_ensemble(models: List[nn.Module], x: torch.Tensor) -> Dict[str, torch.Tensor]:
    """
    Aggregates M independently trained 3D U-Net models into:
    - seg_probs: mean predictive probability
    - u_a_map: expected entropy E_m[H(p_m)] (aleatoric proxy)
    - u_d_map: Jensen-Shannon / mutual information H(E_m[p_m]) - E_m[H(p_m)] (epistemic proxy)
    """
    prob_sum = None
    ent_sum = None
    for m in models:
        m.eval()
        logits = m(x)["seg_logits"].float()
        probs = F.softmax(logits, dim=1)
        ent = _normalized_entropy(probs)
        prob_sum = probs if prob_sum is None else (prob_sum + probs)
        ent_sum = ent if ent_sum is None else (ent_sum + ent)

    mean_probs = prob_sum / float(len(models))
    total_ent = _normalized_entropy(mean_probs)
    aleatoric = ent_sum / float(len(models))
    epistemic = (total_ent - aleatoric).clamp(min=0.0)
    return {
        "seg_probs": mean_probs,
        "seg_logits": torch.log(mean_probs.clamp(min=1e-7)),
        "u_a_map": aleatoric,
        "u_d_map": epistemic,
        "total_entropy": total_ent,
        "u_d_case": epistemic.mean(dim=(2, 3, 4)),
    }
