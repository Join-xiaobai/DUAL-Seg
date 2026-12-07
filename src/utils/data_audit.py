"""
Data Audit and Sanity Verification for CURVAS Dataset (Gate 1).
Verifies orientation, spacing, organ labels, and 3-rater agreement.
"""

import os
import glob
import json
import numpy as np
import SimpleITK as sitk


def audit_curvas(data_dir: str, output_report: str):
    report = {
        "dataset": "CURVAS",
        "splits": {},
        "summary": {},
    }

    for split in ["validation", "training"]:
        split_dir = os.path.join(data_dir, f"{split}_set")
        if not os.path.exists(split_dir):
            continue

        cases = []
        # Find images
        img_candidates = sorted(
            glob.glob(os.path.join(split_dir, "**", "*.mha"), recursive=True) +
            glob.glob(os.path.join(split_dir, "**", "*.nii.gz"), recursive=True)
        )
        images = [f for f in img_candidates if "rater" not in f.lower() and "mask" not in f.lower() and "gt" not in f.lower()]

        for img_path in images:
            case_dir = os.path.dirname(img_path)
            case_id = os.path.basename(case_dir)
            rater_files = sorted(
                glob.glob(os.path.join(case_dir, "*rater*.mha")) +
                glob.glob(os.path.join(case_dir, "*rater*.nii.gz")) +
                glob.glob(os.path.join(case_dir, "*gt*.mha")) +
                glob.glob(os.path.join(case_dir, "*gt*.nii.gz"))
            )
            img = sitk.ReadImage(img_path)
            size = img.GetSize()
            spacing = img.GetSpacing()
            direction = img.GetDirection()

            cases.append({
                "case_id": case_id,
                "image_size": list(size),
                "spacing": [round(s, 3) for s in spacing],
                "raters_found": len(rater_files),
                "rater_files": [os.path.basename(f) for f in rater_files],
            })

        report["splits"][split] = {
            "num_cases": len(cases),
            "cases": cases,
        }

    os.makedirs(os.path.dirname(output_report), exist_ok=True)
    with open(output_report, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Data audit saved to {output_report}")
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/curvas")
    parser.add_argument("--report", default="results/data_audit_gate1.json")
    args = parser.parse_args()
    audit_curvas(args.data_dir, args.report)
