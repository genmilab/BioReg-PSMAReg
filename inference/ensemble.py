"""Weighted average of the displacement fields of several networks.

    python inference/ensemble.py <out_dir> <dir1> <dir2> ... --weights w1,w2,...

Each input directory holds disp_<id>_00_<id>_01.nii.gz fields; weights are normalised to sum to 1.
BioReg averages its five members with weights 0.30, 0.24, 0.18, 0.14, 0.14.
"""
import argparse
import glob
import os

import nibabel as nib
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--weights", default=None, help="comma-separated, one per input directory")
    args = ap.parse_args()
    weights = [float(x) for x in args.weights.split(",")] if args.weights else [1.0] * len(args.dirs)
    if len(weights) != len(args.dirs):
        ap.error("--weights needs one value per input directory")
    w = np.array(weights, dtype=np.float32)
    w = w / w.sum()
    os.makedirs(args.out_dir, exist_ok=True)
    names = sorted(os.path.basename(f) for f in glob.glob(os.path.join(args.dirs[0], "*.nii.gz")))
    for n in names:
        paths_n = [os.path.join(d, n) for d in args.dirs]
        if not all(os.path.exists(p) for p in paths_n):
            print("skip (missing)", n)
            continue
        imgs = [nib.load(p) for p in paths_n]
        stack = np.stack([im.get_fdata().astype(np.float32) for im in imgs], 0)
        mean = np.tensordot(w, stack, axes=(0, 0)).astype(np.float32)
        nib.save(nib.Nifti1Image(mean, imgs[-1].affine, imgs[-1].header), os.path.join(args.out_dir, n))
    print(f"averaged {len(names)} fields from {len(args.dirs)} networks, weights {w.tolist()} -> {args.out_dir}")


if __name__ == "__main__":
    main()
