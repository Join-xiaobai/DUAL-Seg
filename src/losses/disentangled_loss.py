"""
Disentangled Loss Functions for DUAL-Seg (v2):
- L_seg: Multi-rater Soft Dice + Soft Cross-Entropy (drives primary backbone)
- L_annotation (U_A): Weighted BCEWithLogits matching inter-rater Shannon entropy on
  BOTH clean and domain-shifted views (enforcing domain-invariance of U_A)
- L_domain (U_D): Dense + Case-level shift detection loss driving U_D -> 0 on clean
  in-domain voxels (even on ambiguous organ boundaries) and U_D -> shift_mask on
  globally or spatially localized domain-shifted inputs, plus clean-view decorrelation
- L_anatomy: Mild 3D spatial smoothness regularization on foreground probabilities
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class SoftDiceLoss(nn.Module):
    def __init__(self, smooth: float = 1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        probs: (B, C, D, H, W)
        targets: (B, C, D, H, W) soft distribution or one-hot
        """
        dims = (2, 3, 4)
        intersection = torch.sum(probs * targets, dim=dims)
        cardinality = torch.sum(probs + targets, dim=dims)
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        loss = 1.0 - torch.mean(dice[:, 1:])
        return loss


class SoftCrossEntropyLoss(nn.Module):
    def __init__(self, eps: float = 1e-7):
        super().__init__()
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=1)
        loss = -torch.sum(targets * log_probs, dim=1).mean()
        return loss


class DUALSegLoss(nn.Module):
    def __init__(
        self,
        lambda_a: float = 1.0,
        lambda_d: float = 1.0,
        lambda_anat: float = 0.05,
        lambda_case: float = 0.5,
        lambda_ua_inv: float = 0.5,
        lambda_decorr: float = 0.05,
        ua_pos_weight: float = 5.0,
        disentangle_mode: str = "v2",
    ):
        super().__init__()
        self.lambda_a = lambda_a
        self.lambda_d = lambda_d
        self.lambda_anat = lambda_anat
        self.lambda_case = lambda_case
        self.lambda_ua_inv = lambda_ua_inv
        self.lambda_decorr = lambda_decorr
        self.ua_pos_weight = ua_pos_weight
        self.disentangle_mode = disentangle_mode

        self.dice_loss = SoftDiceLoss()
        self.ce_loss = SoftCrossEntropyLoss()
        self.bce_logits = nn.BCEWithLogitsLoss()

    def _anatomy_smoothness_loss(self, probs: torch.Tensor) -> torch.Tensor:
        dz = torch.abs(probs[:, :, 1:, :, :] - probs[:, :, :-1, :, :]).mean()
        dy = torch.abs(probs[:, :, :, 1:, :] - probs[:, :, :, :-1, :]).mean()
        dx = torch.abs(probs[:, :, :, :, 1:] - probs[:, :, :, :, :-1]).mean()
        return dz + dy + dx

    def _weighted_ua_bce(self, u_a_logits: torch.Tensor, true_entropy: torch.Tensor) -> torch.Tensor:
        bce_voxel = F.binary_cross_entropy_with_logits(u_a_logits, true_entropy, reduction="none")
        weights = 1.0 + (self.ua_pos_weight - 1.0) * (true_entropy > 0.05).float()
        return (bce_voxel * weights).sum() / weights.sum().clamp(min=1.0)

    @staticmethod
    def _clean_decorrelation_penalty(u_a_map: torch.Tensor, u_d_map: torch.Tensor) -> torch.Tensor:
        """Penalizes squared Pearson correlation between U_A and U_D on clean scans."""
        ua_flat = u_a_map.detach().float().reshape(-1)
        ud_flat = u_d_map.float().reshape(-1)
        ua_c = ua_flat - ua_flat.mean()
        ud_c = ud_flat - ud_flat.mean()
        denom = torch.sqrt((ua_c.pow(2).sum() + 1e-6) * (ud_c.pow(2).sum() + 1e-6))
        corr = (ua_c * ud_c).sum() / denom
        return corr.pow(2)

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
        perturb_outputs: Optional[Dict[str, torch.Tensor]] = None,
        shift_mask: Optional[torch.Tensor] = None,
        shift_case_target: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        logits = outputs["seg_logits"]
        probs = F.softmax(logits, dim=1)
        u_a_logits = outputs["u_a_logits"]
        u_d_logits = outputs["u_d_logits"]
        u_d_map = outputs["u_d_map"]

        soft_target = batch["soft_label"]
        true_entropy = torch.clamp(batch["rater_entropy"].unsqueeze(1), 0.0, 1.0)

        # 1. Primary Multi-Rater Segmentation Loss
        loss_ce = self.ce_loss(logits, soft_target)
        loss_dice = self.dice_loss(probs, soft_target)
        loss_seg = loss_ce + loss_dice

        # Legacy mode preserved for exact backward compatibility
        if self.disentangle_mode == "legacy":
            loss_a = self.bce_logits(u_a_logits, true_entropy)
            if perturb_outputs is not None:
                perturb_probs = F.softmax(perturb_outputs["seg_logits"], dim=1)
                div = torch.clamp(torch.sum(torch.abs(probs - perturb_probs), dim=1, keepdim=True).detach(), 0.0, 1.0)
                loss_d = F.mse_loss(u_d_map, div)
            else:
                loss_d = torch.zeros(1, device=logits.device).squeeze()
            loss_anat = self._anatomy_smoothness_loss(probs)
            loss_total = loss_seg + self.lambda_a * loss_a + self.lambda_d * loss_d + self.lambda_anat * loss_anat
            return {
                "loss_total": loss_total,
                "loss_seg": loss_seg,
                "loss_ce": loss_ce,
                "loss_dice": loss_dice,
                "loss_a": loss_a,
                "loss_d": loss_d,
                "loss_d_case": torch.zeros(1, device=logits.device).squeeze(),
                "loss_anat": loss_anat,
            }

        # 2. Disentangled U_A Loss:
        # Matches ground-truth expert disagreement on clean views AND remains invariant
        # on domain-shifted views (anatomical ambiguity does not depend on scanner noise).
        loss_a_clean = self._weighted_ua_bce(u_a_logits, true_entropy)
        if perturb_outputs is not None and self.lambda_a > 0.0:
            loss_a_shift = self._weighted_ua_bce(perturb_outputs["u_a_logits"], true_entropy)
            loss_a = loss_a_clean + self.lambda_ua_inv * loss_a_shift
        else:
            loss_a = loss_a_clean

        # 3. Disentangled U_D Loss:
        # Clean voxels -> target 0 (even at high-ambiguity organ boundaries!)
        # Shifted voxels -> target shift_mask in [0, 1] (global or spatially localized)
        zero_dense = torch.zeros_like(u_d_logits)
        loss_d_clean = F.binary_cross_entropy_with_logits(u_d_logits, zero_dense)
        loss_d_case = torch.zeros(1, device=logits.device).squeeze()

        if perturb_outputs is not None and self.lambda_d > 0.0:
            if shift_mask is None:
                shift_mask = torch.ones_like(u_d_logits)
            shift_mask = shift_mask.to(device=u_d_logits.device, dtype=u_d_logits.dtype)
            loss_d_shift = F.binary_cross_entropy_with_logits(
                perturb_outputs["u_d_logits"], shift_mask
            )
            loss_decorr = self._clean_decorrelation_penalty(outputs["u_a_map"], u_d_map)
            loss_d = 0.5 * (loss_d_clean + loss_d_shift) + self.lambda_decorr * loss_decorr

            # Case-level domain novelty loss (activates u_d_case_head)
            if "u_d_case_logits" in outputs and "u_d_case_logits" in perturb_outputs:
                clean_case_target = torch.zeros_like(outputs["u_d_case_logits"])
                if shift_case_target is None:
                    shift_case_target = torch.ones_like(perturb_outputs["u_d_case_logits"])
                shift_case_target = shift_case_target.to(
                    device=outputs["u_d_case_logits"].device,
                    dtype=outputs["u_d_case_logits"].dtype,
                )
                loss_case_clean = F.binary_cross_entropy_with_logits(
                    outputs["u_d_case_logits"], clean_case_target
                )
                loss_case_shift = F.binary_cross_entropy_with_logits(
                    perturb_outputs["u_d_case_logits"], shift_case_target
                )
                loss_d_case = 0.5 * (loss_case_clean + loss_case_shift)
        else:
            loss_d = torch.zeros(1, device=logits.device).squeeze()

        # 4. Anatomy Smoothness Regularization
        loss_anat = self._anatomy_smoothness_loss(probs) if self.lambda_anat > 0.0 else torch.zeros(1, device=logits.device).squeeze()

        loss_total = (
            loss_seg
            + self.lambda_a * loss_a
            + self.lambda_d * (loss_d + self.lambda_case * loss_d_case)
            + self.lambda_anat * loss_anat
        )

        return {
            "loss_total": loss_total,
            "loss_seg": loss_seg,
            "loss_ce": loss_ce,
            "loss_dice": loss_dice,
            "loss_a": loss_a,
            "loss_d": loss_d,
            "loss_d_case": loss_d_case,
            "loss_anat": loss_anat,
        }
