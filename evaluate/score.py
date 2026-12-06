"""Score displacement fields on the held-out pairs with the official PSMAReg metrics.

    python evaluate/score.py outputs/bioreg
    python evaluate/score.py bioreg=outputs/bioreg ensemble=outputs/ensemble --json outputs/scores.json

Each argument is a directory of disp_<id>_00_<id>_01.nii.gz fields, optionally named NAME=DIR.
Half-resolution (3, 96, 96, 144) and full-resolution (3, 192, 192, 288) fields are both accepted.
Prints per-subject metrics and mean +- std (population std, as in results/heldout_scores.json).
Subject 0359 is excluded by default, as in the paper.
"""
import argparse
import json
import os
import sys

import nibabel as nib
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bioreg import paths                              # noqa: E402
from bioreg.data import resolve, subject_split        # noqa: E402
from bioreg.metrics import ScorerST, score_disp_low   # noqa: E402

KEYS = ["DSC", "HD95", "MTV", "TLG", "NDV"]


def load(rel):
    return nib.load(resolve(paths.DATA, rel)).get_fdata().astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="DIR or NAME=DIR")
    ap.add_argument("--exclude", nargs="*", default=["0359"], help="subject ids to skip (default: 0359)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--json", default=None, help="write per-subject and mean +- std metrics to this file")
    args = ap.parse_args()

    _, held_out = subject_split(paths.DATASET_JSON, 16)
    d = json.load(open(paths.DATASET_JSON))
    entries = [e for e in d["training_paired"] if e["subject"] in held_out and "Follow-up 01 CT" in e]
    scorer = ScorerST(paths.INPUT_SHAPE).to(args.device)
    results, cache = {}, {}
    for run in args.runs:
        name, pdir = run.split("=", 1) if "=" in run else (os.path.basename(os.path.normpath(run)), run)
        rows = {}
        for e in entries:
            sid = e["subject"].split("_")[-1]
            if sid in args.exclude:
                continue
            p = os.path.join(pdir, f"disp_{sid}_00_{sid}_01.nii.gz")
            if not os.path.exists(p):
                print(f"{name} {sid} missing", flush=True)
                continue
            if sid not in cache:
                cache[sid] = dict(
                    ct_lbls_fx=load(e.get("CT Label") or e.get("Baseline CT Label")),
                    ct_lbls_mv=load(e["Follow-up 01 CT Label"]),
                    pet_lbls_mv=load(e["Follow-up 01 PET Label"]),
                    pet_img_mv=load(e["Follow-up 01 PET"]),
                    ct_img_fx=load(e.get("CT") or e.get("Baseline CT")))
            disp = nib.load(p).get_fdata().astype(np.float32)
            full_res = disp.shape[-1] == 288 or disp.shape[1] == 192
            m = score_disp_low(disp, **cache[sid], spacing=paths.SPACING, device=args.device,
                               scorer_st=scorer, full_res=full_res)
            rows[sid] = {k: float(v) for k, v in m.items()}
            print(f"{name} {sid}  " + "  ".join(f"{k} {rows[sid][k]:.4f}" for k in KEYS), flush=True)
        if not rows:
            continue
        agg = {k: [float(np.nanmean([r[k] for r in rows.values()])),
                   float(np.nanstd([r[k] for r in rows.values()]))] for k in KEYS}
        results[name] = {"n": len(rows), "mean_std": agg, "per_subject": rows}
        print(f"== {name} (n={len(rows)})  " + "  ".join(f"{k} {agg[k][0]:.4f} ± {agg[k][1]:.4f}" for k in KEYS),
              flush=True)
    if args.json:
        json.dump(results, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
