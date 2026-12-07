"""
CURVAS Multi-Rater Abdominal CT Dataset Loader (v2 — Compact Full-Volume + RAM Cache).

Supports BOTH:
1. Compact full-volume `.pt` files (`raters_packed` uint8 + fp16 `image`):
   - Losslessly reconstructs 3 rater masks, 4-channel `soft_label`, `consensus`, and
     `rater_entropy` on-the-fly in O(1) via precomputed 64-entry lookup tables.
2. Legacy ROI `.pt` files (`soft_label`, `consensus`, `rater_entropy`) for 100% backward compatibility.

Key speed & rigor upgrades:
- Optional in-RAM volume caching (`cache_in_ram=True`): eliminates repeated disk reads
  (90 compact 2mm volumes use only ~3.2 GB RAM).
- Pre-cached foreground / pancreas / disagreement voxel coordinates per case: eliminates
  per-sample `torch.nonzero()` overhead during training.
- `CURVASFullVolumeDataset`: leak-free full-volume loader for 3D sliding-window validation/testing.
"""

import os
import glob
import math
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Precomputed 64-entry lookup tables for bit-packed 3-rater uint8 encoding:
#   packed = (r0 & 3) | ((r1 & 3) << 2) | ((r2 & 3) << 4),  r_k in {0, 1, 2, 3}
# ---------------------------------------------------------------------------
def _build_packed_lookup_tables() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    soft_lut = np.zeros((64, 4), dtype=np.float32)
    cons_lut = np.zeros((64,), dtype=np.int64)
    ent_lut = np.zeros((64,), dtype=np.float32)
    raters_lut = np.zeros((64, 3), dtype=np.uint8)
    log4 = math.log(4.0)
    eps = 1e-7

    for code in range(64):
        r0 = code & 0x3
        r1 = (code >> 2) & 0x3
        r2 = (code >> 4) & 0x3
        raters_lut[code] = (r0, r1, r2)
        counts = np.bincount([r0, r1, r2], minlength=4).astype(np.float32)
        probs = counts / 3.0
        soft_lut[code] = probs
        cons_lut[code] = int(np.argmax(probs))
        ent = -float(np.sum(probs * np.log(probs + eps))) / log4
        ent_lut[code] = float(np.clip(ent, 0.0, 1.0))

    return (
        torch.from_numpy(soft_lut),
        torch.from_numpy(cons_lut),
        torch.from_numpy(ent_lut),
        torch.from_numpy(raters_lut),
    )


_PACKED_TO_SOFT, _PACKED_TO_CONSENSUS, _PACKED_TO_ENTROPY, _PACKED_TO_RATERS = _build_packed_lookup_tables()


def decode_packed_patch(
    packed_patch: torch.Tensor,
    return_raters: bool = False,
) -> Dict[str, torch.Tensor]:
    """
    Decodes a uint8 bit-packed patch (D, H, W) into:
      - soft_label: (4, D, H, W) float32
      - consensus: (D, H, W) int64
      - rater_entropy: (D, H, W) float32
      - raters (optional): (3, D, H, W) uint8
    """
    idx = packed_patch.long()
    soft = _PACKED_TO_SOFT[idx].permute(3, 0, 1, 2).contiguous()
    consensus = _PACKED_TO_CONSENSUS[idx].contiguous()
    entropy = _PACKED_TO_ENTROPY[idx].contiguous()
    out = {
        "soft_label": soft,
        "consensus": consensus,
        "rater_entropy": entropy,
    }
    if return_raters:
        out["raters"] = _PACKED_TO_RATERS[idx].permute(3, 0, 1, 2).contiguous()
    return out


def _subsample_coords(mask: torch.Tensor, max_points: int = 50000) -> torch.Tensor:
    coords = torch.nonzero(mask, as_tuple=False)
    if coords.shape[0] > max_points:
        step = max(1, coords.shape[0] // max_points)
        coords = coords[::step][:max_points].contiguous()
    return coords.to(torch.int16)


class CURVASDataset(Dataset):
    """
    Patch-based Dataset loader for CURVAS multi-rater abdominal CT.
    Auto-detects compact (`raters_packed`) vs legacy (`soft_label`) `.pt` format.
    """

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        cases: Optional[List[str]] = None,
        patch_size: Tuple[int, int, int] = (32, 128, 128),  # (D, H, W)
        samples_per_volume: int = 4,
        roi_dir: Optional[str] = None,
        augment: Optional[bool] = None,
        fg_prob: float = 0.65,
        cache_in_ram: bool = True,
        return_raters: bool = False,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.split = split
        self.patch_size = tuple(int(x) for x in patch_size)
        self.samples_per_volume = samples_per_volume
        self.augment = (split == "train") if augment is None else augment
        self.fg_prob = fg_prob
        self.cache_in_ram = cache_in_ram
        self.return_raters = return_raters
        if roi_dir is None:
            roi_dir = os.path.join(data_dir, "preprocessed_rois")
        self.roi_dir = roi_dir
        self.cases = self._scan_dataset(cases)
        self._ram_cache: Optional[List[Dict]] = None
        if self.cache_in_ram and len(self.cases) > 0:
            self._ram_cache = [self._load_case_entry(p) for p in self.cases]

    def _scan_dataset(self, case_filter: Optional[List[str]] = None) -> List[str]:
        if not os.path.exists(self.roi_dir):
            return []
        all_pt_files = sorted(glob.glob(os.path.join(self.roi_dir, "*.pt")))
        case_filter_set = set(case_filter) if case_filter is not None else None
        case_paths = []
        for p in all_pt_files:
            cid = os.path.splitext(os.path.basename(p))[0]
            if case_filter_set is None or cid in case_filter_set:
                case_paths.append(p)
        return case_paths

    def _load_case_entry(self, path: str) -> Dict:
        data = torch.load(path, map_location="cpu", weights_only=False)
        is_compact = "raters_packed" in data
        entry = {
            "case_id": data["case_id"],
            "is_compact": is_compact,
            "spacing_zyx": tuple(data.get("spacing_zyx", (1.0, 1.0, 1.0))),
            "image": data["image"],  # keep fp16 in RAM!
        }
        if is_compact:
            packed = data["raters_packed"]  # uint8
            entry["raters_packed"] = packed
            if self.split == "train":
                # Fast foreground & pancreas coordinate index (no decode needed)
                fg_mask = packed > 0
                panc_mask = ((packed & 0x3) == 1) | (((packed >> 2) & 0x3) == 1) | (((packed >> 4) & 0x3) == 1)
                entry["fg_coords"] = _subsample_coords(fg_mask)
                entry["panc_coords"] = _subsample_coords(panc_mask)
        else:
            entry["soft_label"] = data["soft_label"]
            entry["consensus"] = data["consensus"]
            entry["rater_entropy"] = data["rater_entropy"]
            if self.split == "train":
                cons = data["consensus"]
                entry["fg_coords"] = _subsample_coords(cons > 0)
                entry["panc_coords"] = _subsample_coords(cons == 1)
        return entry

    def __len__(self) -> int:
        return len(self.cases) * self.samples_per_volume

    def _deterministic_origin(self, D: int, H: int, W: int, sub_idx: int) -> Tuple[int, int, int]:
        pd, ph, pw = self.patch_size
        max_z = max(0, D - pd)
        max_y = max(0, H - ph)
        max_x = max(0, W - pw)
        if self.samples_per_volume <= 1:
            return max_z // 2, max_y // 2, max_x // 2

        frac_z = sub_idx / max(self.samples_per_volume - 1, 1)
        # For full-body CT volumes (D > 260), span the central thoraco-abdominal band [0.20, 0.78]
        # (purely geometric, zero label info) instead of empty neck/pelvis extremes.
        if D > 260:
            frac_z = 0.20 + 0.58 * frac_z
        z0 = int(round(frac_z * max_z))
        axial_anchors = [
            (0.50, 0.50),
            (0.30, 0.35),
            (0.70, 0.65),
            (0.35, 0.70),
            (0.65, 0.30),
            (0.25, 0.50),
            (0.75, 0.50),
            (0.50, 0.25),
        ]
        ay, ax = axial_anchors[sub_idx % len(axial_anchors)]
        y0 = int(round(ay * max_y))
        x0 = int(round(ax * max_x))
        return z0, y0, x0

    def _random_train_origin(self, entry: Dict, D: int, H: int, W: int) -> Tuple[int, int, int]:
        pd, ph, pw = self.patch_size
        max_z = max(0, D - pd)
        max_y = max(0, H - ph)
        max_x = max(0, W - pw)

        if np.random.rand() < self.fg_prob:
            panc_coords = entry.get("panc_coords")
            fg_coords = entry.get("fg_coords")
            coords = panc_coords if (panc_coords is not None and panc_coords.shape[0] > 0 and np.random.rand() < 0.4) else fg_coords
            if coords is None or coords.shape[0] == 0:
                coords = fg_coords
            if coords is not None and coords.shape[0] > 0:
                pick = coords[np.random.randint(0, coords.shape[0])]
                cz, cy, cx = int(pick[0]), int(pick[1]), int(pick[2])
                jz = np.random.randint(-pd // 4, pd // 4 + 1)
                jy = np.random.randint(-ph // 4, ph // 4 + 1)
                jx = np.random.randint(-pw // 4, pw // 4 + 1)
                z0 = int(np.clip(cz - pd // 2 + jz, 0, max_z))
                y0 = int(np.clip(cy - ph // 2 + jy, 0, max_y))
                x0 = int(np.clip(cx - pw // 2 + jx, 0, max_x))
                return z0, y0, x0

        z0 = np.random.randint(0, max_z + 1)
        y0 = np.random.randint(0, max_y + 1)
        x0 = np.random.randint(0, max_x + 1)
        return z0, y0, x0

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        case_idx = idx // self.samples_per_volume
        sub_idx = idx % self.samples_per_volume
        entry = self._ram_cache[case_idx] if self._ram_cache is not None else self._load_case_entry(self.cases[case_idx])

        img_vol = entry["image"]  # fp16 (D, H, W)
        D, H, W = img_vol.shape
        pd, ph, pw = self.patch_size

        # Choose crop origin before slicing/casting to float32 (minimal work!)
        if self.split == "train":
            z0, y0, x0 = self._random_train_origin(entry, max(D, pd), max(H, ph), max(W, pw))
        else:
            z0, y0, x0 = self._deterministic_origin(max(D, pd), max(H, ph), max(W, pw), sub_idx)

        z1 = min(D, z0 + pd)
        y1 = min(H, y0 + ph)
        x1 = min(W, x0 + pw)

        img_patch = img_vol[z0:z1, y0:y1, x0:x1].float()
        pad_d = max(0, pd - img_patch.shape[0])
        pad_h = max(0, ph - img_patch.shape[1])
        pad_w = max(0, pw - img_patch.shape[2])

        raters_patch = None
        if entry["is_compact"]:
            packed_patch = entry["raters_packed"][z0:z1, y0:y1, x0:x1]
            if pad_d > 0 or pad_h > 0 or pad_w > 0:
                img_patch = torch.nn.functional.pad(img_patch, (0, pad_w, 0, pad_h, 0, pad_d))
                packed_patch = torch.nn.functional.pad(packed_patch, (0, pad_w, 0, pad_h, 0, pad_d))
            decoded = decode_packed_patch(packed_patch, return_raters=self.return_raters)
            soft_patch = decoded["soft_label"]
            consensus_patch = decoded["consensus"]
            entropy_patch = decoded["rater_entropy"]
            if self.return_raters:
                raters_patch = decoded["raters"]
        else:
            soft_patch = entry["soft_label"][:, z0:z1, y0:y1, x0:x1].float()
            consensus_patch = entry["consensus"][z0:z1, y0:y1, x0:x1].long()
            entropy_patch = entry["rater_entropy"][z0:z1, y0:y1, x0:x1].float()
            if pad_d > 0 or pad_h > 0 or pad_w > 0:
                img_patch = torch.nn.functional.pad(img_patch, (0, pad_w, 0, pad_h, 0, pad_d))
                soft_patch = torch.nn.functional.pad(soft_patch, (0, pad_w, 0, pad_h, 0, pad_d))
                consensus_patch = torch.nn.functional.pad(consensus_patch, (0, pad_w, 0, pad_h, 0, pad_d))
                entropy_patch = torch.nn.functional.pad(entropy_patch, (0, pad_w, 0, pad_h, 0, pad_d))

        # Strictly intensity-preserving isometric 3D augmentations (flips + axial 90-deg rotations;
        # zero interpolation blur so clean CT HU & directional gradient stats for U_D stay exact)
        if self.augment:
            for dim_img, dim_ch in [(1, 2), (2, 3)]:
                if np.random.rand() < 0.5:
                    img_patch = torch.flip(img_patch, dims=[dim_img])
                    soft_patch = torch.flip(soft_patch, dims=[dim_ch])
                    consensus_patch = torch.flip(consensus_patch, dims=[dim_img])
                    entropy_patch = torch.flip(entropy_patch, dims=[dim_img])
                    if raters_patch is not None:
                        raters_patch = torch.flip(raters_patch, dims=[dim_ch])
            # Random 90-degree rotation in axial (H, W) plane when H == W
            if ph == pw and np.random.rand() < 0.5:
                k_rot = int(np.random.randint(1, 4))
                img_patch = torch.rot90(img_patch, k=k_rot, dims=[1, 2])
                soft_patch = torch.rot90(soft_patch, k=k_rot, dims=[2, 3])
                consensus_patch = torch.rot90(consensus_patch, k=k_rot, dims=[1, 2])
                entropy_patch = torch.rot90(entropy_patch, k=k_rot, dims=[1, 2])
                if raters_patch is not None:
                    raters_patch = torch.rot90(raters_patch, k=k_rot, dims=[2, 3])

        item = {
            "case_id": entry["case_id"],
            "image": img_patch.unsqueeze(0).contiguous(),   # (1, pd, ph, pw)
            "consensus": consensus_patch.contiguous(),      # (pd, ph, pw)
            "soft_label": soft_patch.contiguous(),          # (4, pd, ph, pw)
            "rater_entropy": entropy_patch.contiguous(),    # (pd, ph, pw)
        }
        if raters_patch is not None:
            item["raters"] = raters_patch.contiguous()      # (3, pd, ph, pw)
        return item


class CURVASFullVolumeDataset(Dataset):
    """
    Leak-free full-volume Dataset for 3D sliding-window validation and test evaluation.
    Returns full resampled body volumes with exact 3-rater masks and physical spacing.
    """

    def __init__(
        self,
        roi_dir: str,
        cases: Optional[List[str]] = None,
        cache_in_ram: bool = True,
    ):
        super().__init__()
        self.roi_dir = roi_dir
        self.cache_in_ram = cache_in_ram
        all_pt = sorted(glob.glob(os.path.join(roi_dir, "*.pt")))
        case_filter_set = set(cases) if cases is not None else None
        self.cases = [
            p for p in all_pt
            if case_filter_set is None or os.path.splitext(os.path.basename(p))[0] in case_filter_set
        ]
        self._ram_cache: Optional[List[Dict]] = None
        if self.cache_in_ram and len(self.cases) > 0:
            self._ram_cache = [torch.load(p, map_location="cpu", weights_only=False) for p in self.cases]

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, idx: int) -> Dict:
        data = self._ram_cache[idx] if self._ram_cache is not None else torch.load(
            self.cases[idx], map_location="cpu", weights_only=False
        )
        img = data["image"].float().unsqueeze(0).contiguous()  # (1, D, H, W)
        spacing_zyx = tuple(float(s) for s in data.get("spacing_zyx", (2.0, 2.0, 2.0)))

        if "raters_packed" in data:
            decoded = decode_packed_patch(data["raters_packed"], return_raters=True)
            out = {
                "case_id": data["case_id"],
                "subset": data.get("subset", "unknown"),
                "spacing_zyx": torch.tensor(spacing_zyx, dtype=torch.float32),
                "image": img,
                "raters": decoded["raters"],
                "consensus": decoded["consensus"],
                "soft_label": decoded["soft_label"],
                "rater_entropy": decoded["rater_entropy"],
            }
        else:
            out = {
                "case_id": data["case_id"],
                "subset": data.get("subset", "unknown"),
                "spacing_zyx": torch.tensor(spacing_zyx, dtype=torch.float32),
                "image": img,
                "consensus": data["consensus"].long(),
                "soft_label": data["soft_label"].float(),
                "rater_entropy": data["rater_entropy"].float(),
            }
        return out
