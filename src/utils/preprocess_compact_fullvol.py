"""
Compact, Leak-Free Full-Volume Preprocessor for CURVAS (90-case scale).

Key design choices:
1. Leak-free CT body bounding box (HU > -500 with physical margin; ZERO ground-truth mask leakage).
2. Resampling to isotropic 2.0 mm spacing (configurable), matching standard abdominal CT 3D networks
   and making directional Z-vs-XY appearance descriptors physically isotropic.
3. Ultra-compact lossless multi-rater encoding:
   - `image`: float16 normalized to [0, 1] over soft-tissue HU window [-125, 275] (2 bytes/voxel)
   - `raters_packed`: uint8 bit-packed 3 raters `r0 | (r1 << 2) | (r2 << 4)` (1 byte/voxel)
   Total: ~35 MB/case (~3.2 GB for all 90 full volumes vs ~30 GB in legacy ROI format).
4. Incremental & atomic: skips existing valid `.pt` files and safely ignores incomplete cases while
   `testing_set` is still syncing. Uses multiprocessing across CPU cores.
"""

import os
import gc
import json
import time
import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F


REQUIRED_FILES = (
    "image.nii.gz",
    "annotation_1.nii.gz",
    "annotation_2.nii.gz",
    "annotation_3.nii.gz",
)


def pack_raters_uint8(r0: np.ndarray, r1: np.ndarray, r2: np.ndarray) -> np.ndarray:
    """Losslessly packs 3 uint8 masks with values in {0, 1, 2, 3} into one uint8 array."""
    return (
        (r0.astype(np.uint8) & 0x3)
        | ((r1.astype(np.uint8) & 0x3) << 2)
        | ((r2.astype(np.uint8) & 0x3) << 4)
    )


def unpack_raters_torch(packed: torch.Tensor) -> torch.Tensor:
    """Unpacks uint8 tensor (...,) into (3, ...) uint8 tensor of rater labels in {0, 1, 2, 3}."""
    r0 = packed & 0x3
    r1 = (packed >> 2) & 0x3
    r2 = (packed >> 4) & 0x3
    return torch.stack([r0, r1, r2], dim=0)


def _compute_leakfree_body_bbox(
    img_zyx: np.ndarray,
    spacing_zyx: Tuple[float, float, float],
    hu_thresh: float = -500.0,
    margin_mm: float = 12.0,
) -> Tuple[int, int, int, int, int, int]:
    """Computes a leak-free CT body bounding box using ONLY intensity (HU > -500)."""
    D, H, W = img_zyx.shape
    body = img_zyx > hu_thresh
    if not np.any(body):
        return 0, D, 0, H, 0, W

    # Fast axis projections (avoids allocating huge argwhere array on 512x512x1000 CT)
    z_any = np.any(body, axis=(1, 2))
    y_any = np.any(body, axis=(0, 2))
    x_any = np.any(body, axis=(0, 1))

    z_idx = np.flatnonzero(z_any)
    y_idx = np.flatnonzero(y_any)
    x_idx = np.flatnonzero(x_any)

    mz = int(np.ceil(margin_mm / max(spacing_zyx[0], 1e-3)))
    my = int(np.ceil(margin_mm / max(spacing_zyx[1], 1e-3)))
    mx = int(np.ceil(margin_mm / max(spacing_zyx[2], 1e-3)))

    z0 = max(0, int(z_idx[0]) - mz)
    z1 = min(D, int(z_idx[-1]) + 1 + mz)
    y0 = max(0, int(y_idx[0]) - my)
    y1 = min(H, int(y_idx[-1]) + 1 + my)
    x0 = max(0, int(x_idx[0]) - mx)
    x1 = min(W, int(x_idx[-1]) + 1 + mx)
    return z0, z1, y0, y1, x0, x1


def _resample_volume_torch(
    arr_zyx: np.ndarray,
    new_shape_zyx: Tuple[int, int, int],
    mode: str,
) -> np.ndarray:
    """Resamples 3D array (Z, Y, X) via PyTorch CPU interpolate (fast & exact)."""
    t = torch.from_numpy(np.ascontiguousarray(arr_zyx)).unsqueeze(0).unsqueeze(0).float()
    if mode == "trilinear":
        out = F.interpolate(t, size=new_shape_zyx, mode="trilinear", align_corners=False)
    else:
        out = F.interpolate(t, size=new_shape_zyx, mode="nearest")
    return out[0, 0].numpy()


def _is_complete_case(case_dir: str) -> bool:
    for fname in REQUIRED_FILES:
        fpath = os.path.join(case_dir, fname)
        if not os.path.isfile(fpath) or os.path.getsize(fpath) < 1024:
            return False
    return True


def _process_single_case(task: Tuple[str, str, str, str, Tuple[float, float, float], Tuple[float, float], bool]) -> Dict:
    subset, case_id, case_dir, out_path, target_spacing_zyx, hu_window, overwrite = task
    t0 = time.time()

    if (not overwrite) and os.path.isfile(out_path) and os.path.getsize(out_path) > 1024:
        return {
            "case_id": case_id,
            "subset": subset,
            "status": "skipped",
            "size_mb": round(os.path.getsize(out_path) / 1e6, 2),
        }

    if not _is_complete_case(case_dir):
        return {
            "case_id": case_id,
            "subset": subset,
            "status": "incomplete_raw",
        }

    try:
        # Limit per-worker torch threads to avoid oversubscription under ProcessPoolExecutor
        torch.set_num_threads(2)

        img_nib = nib.load(os.path.join(case_dir, "image.nii.gz"))
        orig_spacing_xyz = tuple(float(z) for z in img_nib.header.get_zooms()[:3])
        orig_spacing_zyx = (orig_spacing_xyz[2], orig_spacing_xyz[1], orig_spacing_xyz[0])

        # Load float32 via get_fdata (applies NIfTI scl_slope/inter for accurate HU), then transpose -> (Z, Y, X)
        img_zyx = np.transpose(img_nib.get_fdata(dtype=np.float32), (2, 1, 0))
        orig_shape_zyx = tuple(int(s) for s in img_zyx.shape)

        # Leak-free CT body bounding box
        z0, z1, y0, y1, x0, x1 = _compute_leakfree_body_bbox(img_zyx, orig_spacing_zyx)
        img_crop = np.ascontiguousarray(img_zyx[z0:z1, y0:y1, x0:x1])
        del img_zyx, img_nib

        # In-place soft-tissue window normalization BEFORE resampling (keeps clean [0, 1] range)
        lo, hi = hu_window
        np.clip(img_crop, lo, hi, out=img_crop)
        img_crop -= lo
        img_crop /= (hi - lo + 1e-7)

        # Compute target isotropic shape
        new_shape_zyx = tuple(
            max(16, int(round(s * (sp / tsp))))
            for s, sp, tsp in zip(img_crop.shape, orig_spacing_zyx, target_spacing_zyx)
        )
        img_res = _resample_volume_torch(img_crop, new_shape_zyx, mode="trilinear")
        del img_crop
        img_res = np.clip(img_res, 0.0, 1.0).astype(np.float16)

        raters_res = []
        for idx in (1, 2, 3):
            r_nib = nib.load(os.path.join(case_dir, f"annotation_{idx}.nii.gz"))
            # Slice cropped body bbox via ArrayProxy & round before uint8 (avoids float64 0.9999999997 truncation!)
            r_crop_xyz = np.rint(np.asarray(r_nib.dataobj[x0:x1, y0:y1, z0:z1], dtype=np.float32)).astype(np.uint8)
            r_crop = np.ascontiguousarray(np.transpose(r_crop_xyz, (2, 1, 0)))
            del r_crop_xyz, r_nib
            r_res = _resample_volume_torch(r_crop, new_shape_zyx, mode="nearest").astype(np.uint8)
            del r_crop
            np.clip(r_res, 0, 3, out=r_res)
            raters_res.append(r_res)
        gc.collect()

        packed = pack_raters_uint8(raters_res[0], raters_res[1], raters_res[2])

        # Lightweight organ & disagreement metadata (great for auditing & stratification)
        union_fg = (raters_res[0] > 0) | (raters_res[1] > 0) | (raters_res[2] > 0)
        disagree = (raters_res[0] != raters_res[1]) | (raters_res[1] != raters_res[2]) | (raters_res[0] != raters_res[2])
        voxel_vol_ml = float(np.prod(target_spacing_zyx)) / 1000.0
        organ_stats = {}
        for cid, cname in [(1, "pancreas"), (2, "kidney"), (3, "liver")]:
            vols_ml = [float((r == cid).sum()) * voxel_vol_ml for r in raters_res]
            # Pairwise inter-rater Dice for this organ
            pair_dices = []
            for a, b in [(0, 1), (0, 2), (1, 2)]:
                ma = raters_res[a] == cid
                mb = raters_res[b] == cid
                denom = int(ma.sum()) + int(mb.sum())
                if denom > 0:
                    pair_dices.append(2.0 * int(np.logical_and(ma, mb).sum()) / denom)
            organ_stats[cname] = {
                "present_raters": int(sum(v > 0.0 for v in vols_ml)),
                "mean_vol_ml": round(float(np.mean(vols_ml)), 2),
                "inter_rater_dice": round(float(np.mean(pair_dices)), 4) if pair_dices else None,
            }

        payload = {
            "format_version": "compact_fullvol_v1",
            "case_id": case_id,
            "subset": subset,
            "spacing_zyx": tuple(float(s) for s in target_spacing_zyx),
            "orig_spacing_xyz": orig_spacing_xyz,
            "orig_shape_zyx": orig_shape_zyx,
            "body_bbox_zyx": (z0, z1, y0, y1, x0, x1),
            "hu_window": tuple(float(v) for v in hu_window),
            "image": torch.from_numpy(img_res),           # float16 (D, H, W)
            "raters_packed": torch.from_numpy(packed),    # uint8   (D, H, W)
            "organ_stats": organ_stats,
            "fg_voxels": int(union_fg.sum()),
            "disagree_voxels": int(disagree.sum()),
        }

        tmp_path = out_path + f".tmp.{os.getpid()}"
        torch.save(payload, tmp_path)
        os.replace(tmp_path, out_path)

        size_mb = os.path.getsize(out_path) / 1e6
        return {
            "case_id": case_id,
            "subset": subset,
            "status": "ok",
            "shape_zyx": list(new_shape_zyx),
            "size_mb": round(size_mb, 2),
            "fg_voxels": int(union_fg.sum()),
            "disagree_rate_fg": round(float(disagree[union_fg].mean()), 4) if union_fg.any() else 0.0,
            "organ_stats": organ_stats,
            "elapsed_s": round(time.time() - t0, 2),
        }
    except Exception as exc:
        return {
            "case_id": case_id,
            "subset": subset,
            "status": "error",
            "error": str(exc),
        }


def preprocess_all(
    data_dir: str,
    output_dir: str,
    subsets: List[str],
    target_spacing_zyx: Tuple[float, float, float] = (2.0, 2.0, 2.0),
    hu_window: Tuple[float, float] = (-125.0, 275.0),
    workers: int = 8,
    overwrite: bool = False,
    manifest_path: Optional[str] = None,
) -> Dict:
    os.makedirs(output_dir, exist_ok=True)
    tasks = []
    for subset in subsets:
        sub_dir = os.path.join(data_dir, subset)
        if not os.path.isdir(sub_dir):
            continue
        cases = sorted([
            d for d in os.listdir(sub_dir)
            if os.path.isdir(os.path.join(sub_dir, d)) and d.startswith("UKCHLL")
        ])
        for cid in cases:
            out_path = os.path.join(output_dir, f"{cid}.pt")
            tasks.append((
                subset,
                cid,
                os.path.join(sub_dir, cid),
                out_path,
                target_spacing_zyx,
                hu_window,
                overwrite,
            ))

    print(
        f"Compact full-volume preprocessing: {len(tasks)} candidate cases across {subsets} "
        f"-> spacing={target_spacing_zyx} mm, workers={workers}",
        flush=True,
    )
    t_start = time.time()
    results = []
    if workers <= 1:
        for t in tasks:
            res = _process_single_case(t)
            results.append(res)
            if res["status"] == "ok":
                print(
                    f"  [OK] {res['subset']}/{res['case_id']} shape={res['shape_zyx']} "
                    f"size={res['size_mb']:.1f}MB fg_disagree={res['disagree_rate_fg']:.3f} ({res['elapsed_s']:.1f}s)",
                    flush=True,
                )
            elif res["status"] == "error":
                print(f"  [ERR] {res['subset']}/{res['case_id']}: {res['error']}", flush=True)
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            futs = [ex.submit(_process_single_case, t) for t in tasks]
            for fut in as_completed(futs):
                res = fut.result()
                results.append(res)
                if res["status"] == "ok":
                    print(
                        f"  [OK] {res['subset']}/{res['case_id']} shape={res['shape_zyx']} "
                        f"size={res['size_mb']:.1f}MB fg_disagree={res['disagree_rate_fg']:.3f} ({res['elapsed_s']:.1f}s)",
                        flush=True,
                    )
                elif res["status"] == "error":
                    print(f"  [ERR] {res['subset']}/{res['case_id']}: {res['error']}", flush=True)

    results.sort(key=lambda r: (r["subset"], r["case_id"]))
    n_ok = sum(1 for r in results if r["status"] == "ok")
    n_skip = sum(1 for r in results if r["status"] == "skipped")
    n_inc = sum(1 for r in results if r["status"] == "incomplete_raw")
    n_err = sum(1 for r in results if r["status"] == "error")
    total_mb = sum(r.get("size_mb", 0.0) for r in results if r["status"] in ("ok", "skipped"))

    summary = {
        "output_dir": output_dir,
        "target_spacing_zyx": list(target_spacing_zyx),
        "hu_window": list(hu_window),
        "subsets": subsets,
        "counts": {
            "ok": n_ok,
            "skipped": n_skip,
            "incomplete_raw": n_inc,
            "error": n_err,
            "ready_total": n_ok + n_skip,
        },
        "total_size_mb": round(total_mb, 2),
        "elapsed_s": round(time.time() - t_start, 2),
        "cases": results,
    }
    if manifest_path:
        os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
        with open(manifest_path, "w") as f:
            json.dump(summary, f, indent=2)

    print(
        f"Done in {summary['elapsed_s']:.1f}s | ready={n_ok + n_skip} (new={n_ok}, skipped={n_skip}, "
        f"incomplete={n_inc}, err={n_err}) | total={total_mb / 1024:.2f} GB",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compact leak-free full-volume CURVAS preprocessor")
    parser.add_argument("--data_dir", default="data/curvas")
    parser.add_argument("--output_dir", default="data/curvas/preprocessed_fullvol_2mm")
    parser.add_argument("--subsets", nargs="+", default=["training_set", "validation_set", "testing_set"])
    parser.add_argument("--spacing", nargs=3, type=float, default=[2.0, 2.0, 2.0], help="Target (z, y, x) mm")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--manifest",
        default="results/curvas_compact_2mm_manifest.json",
    )
    args = parser.parse_args()
    preprocess_all(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        subsets=args.subsets,
        target_spacing_zyx=tuple(args.spacing),
        workers=args.workers,
        overwrite=args.overwrite,
        manifest_path=args.manifest,
    )
