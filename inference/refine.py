"""Label-driven test-time refinement with lesion freezing (paper, Sect. 3.3).

Per held-out pair: upsample the ensemble field u_ens (3, 96, 96, 144) x2 -> warp the moving organ
labels into the fixed space (nearest) -> ConvexAdam on the one-hot label maps of the fixed and the
warped moving labels gives a residual r -> lesion freezing r <- r * (1 - l) -> compose
phi(x) = x + r(x) + u_ens(x + r(x)) -> downsample x0.5 -> <out>/disp_<id>_00_<id>_01.nii.gz.

Labels: --labels DIR reads <DIR>/<id>_00.nii[.gz] and <id>_01.nii[.gz] (fused predictions, see
fuse_labels.py); --labels gt uses the reference labels (upper bound).
Lesion freezing (--lesion-damp 1 --lesion-src pet): l = fixed PET > --pet-thresh outside organs
with physiological PSMA uptake or excretion (taken from the fixed labels), dilated by
--lesion-dilate voxels.

BioReg:
    python inference/refine.py outputs/ensemble outputs/bioreg --labels outputs/labels_fused \\
        --lambda-w 0.75 --grid-sp 6 --disp-hw 5 --niter 150 --smooth 0 \\
        --lesion-damp 1.0 --lesion-src pet --pet-thresh 10 --lesion-dilate 3 --exclude 0359
"""
import argparse
import json
import os
import sys

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bioreg import paths                              # noqa: E402
from bioreg.data import subject_split                 # noqa: E402
from bioreg.rigid import compose_fields, warp_volume  # noqa: E402

# TotalSegmentator ids with physiological PSMA uptake or excretion: spleen 1, kidneys 2-3,
# gallbladder 4, liver 5, stomach 6, pancreas 7, adrenal glands 8-9, small bowel 18, duodenum 19,
# colon 20, urinary bladder 21
PHYSIO = [1, 2, 3, 4, 5, 6, 7, 8, 9, 18, 19, 20, 21]


def reference_label(sid, tp, channel="0000"):   # channel 0000 = CT organs, 0001 = PET lesions
    return os.path.join(paths.DATA, "labelsTr", f"PSMARegPSMA_{sid}_{channel}_{tp}.nii.gz")


def predicted_label(label_dir, sid, tp):
    for ext in (".nii.gz", ".nii"):
        q = os.path.join(label_dir, f"{sid}_{tp}{ext}")
        if os.path.exists(q):
            return q
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base", help="directory of ensemble fields")
    ap.add_argument("out")
    ap.add_argument("--labels", default="gt", help="directory of predicted labels, or 'gt' for the reference labels")
    ap.add_argument("--lambda-w", type=float, default=1.25, help="ConvexAdam regularisation (BioReg: 0.75)")
    ap.add_argument("--grid-sp", type=int, default=6)
    ap.add_argument("--disp-hw", type=int, default=4, help="search radius (BioReg: 5)")
    ap.add_argument("--niter", type=int, default=80, help="Adam iterations (BioReg: 150)")
    ap.add_argument("--smooth", type=int, default=0)
    ap.add_argument("--grid-sp-adam", type=int, default=2)
    ap.add_argument("--exclude", default="", help="comma-separated subject ids to skip")
    ap.add_argument("--lesion-damp", type=float, default=0.0,
                    help="lesion freezing: scale the residual by (1 - damp) inside the lesion mask (BioReg: 1.0)")
    ap.add_argument("--lesion-dilate", type=int, default=3)
    ap.add_argument("--lesion-src", default="gt", choices=["gt", "pet"],
                    help="lesion mask from the manual fixed PET-lesion label or from a PET threshold (BioReg: pet)")
    ap.add_argument("--pet-thresh", type=float, default=4.0, help="PET threshold for --lesion-src pet (BioReg: 10)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    from MIR.models.convexAdam.convex_adam_nnUNet import convex_adam
    excl = set(args.exclude.split(",")) if args.exclude else set()

    _, held_out = subject_split(paths.DATASET_JSON, 16)
    d = json.load(open(paths.DATASET_JSON))
    sids = [e["subject"].split("_")[-1] for e in d["training_paired"]
            if e["subject"] in held_out and "Follow-up 01 CT" in e]
    for sid in sids:
        if sid in excl:
            continue
        p = os.path.join(args.base, f"disp_{sid}_00_{sid}_01.nii.gz")
        if not os.path.exists(p):
            print(f"{sid} missing ensemble field", flush=True)
            continue
        base_low = nib.load(p).get_fdata().astype(np.float32)                      # (3, 96, 96, 144)
        E_full = F.interpolate(torch.from_numpy(base_low)[None], scale_factor=2,
                               mode="trilinear", align_corners=False)[0].numpy()   # no value rescaling

        if args.labels == "gt":
            fp, mp = reference_label(sid, "00"), reference_label(sid, "01")
        else:
            fp, mp = predicted_label(args.labels, sid, "00"), predicted_label(args.labels, sid, "01")
            if fp is None or mp is None:
                print(f"{sid} missing predicted labels", flush=True)
                continue
        fx_lab = nib.load(fp).get_fdata().astype(np.float32)
        mv_lab = nib.load(mp).get_fdata().astype(np.float32)

        # moving labels into the fixed space (nearest keeps integer classes)
        mv_lab_warp = warp_volume(mv_lab, E_full, mode="nearest")
        # label-driven ConvexAdam residual (one-hot SSD, a soft multi-label Dice)
        R = convex_adam(torch.from_numpy(fx_lab).float(), torch.from_numpy(mv_lab_warp).float(),
                        lambda_weight=args.lambda_w, grid_sp=args.grid_sp, disp_hw=args.disp_hw,
                        selected_niter=args.niter, selected_smooth=args.smooth,
                        grid_sp_adam=args.grid_sp_adam, ic=True, save_disp=False)   # (1, 3, 192, 192, 288)
        R_cl = np.moveaxis(R[0].detach().cpu().numpy().astype(np.float32), 0, -1)   # (192, 192, 288, 3)

        # lesion freezing: inside dilated lesions the field stays the volume-preserving ensemble field
        if args.lesion_damp > 0:
            les = None
            if args.lesion_src == "gt":
                les_p = reference_label(sid, "00", channel="0001")
                if os.path.exists(les_p):
                    les = (nib.load(les_p).get_fdata() > 0).astype(np.float32)
            else:
                pet_p = os.path.join(paths.DATA, "imagesTr", f"PSMARegPSMA_{sid}_0001_00.nii.gz")
                if os.path.exists(pet_p):
                    les = nib.load(pet_p).get_fdata() > args.pet_thresh
                    physio = np.isin(fx_lab.astype(int), PHYSIO)
                    les = (les & ~physio).astype(np.float32)
            if les is not None and les.sum() > 0:
                if args.lesion_dilate > 0:
                    les = binary_dilation(les, iterations=args.lesion_dilate).astype(np.float32)
                R_cl = R_cl * (1.0 - args.lesion_damp * les[..., None])

        total_full = compose_fields(R_cl, np.moveaxis(E_full, 0, -1))                # (3, 192, 192, 288)
        total_low = F.interpolate(torch.from_numpy(total_full)[None], scale_factor=0.5,
                                  mode="trilinear", align_corners=False)[0].numpy().astype(np.float32)
        img = nib.Nifti1Image(total_low, np.eye(4))
        img.header["pixdim"][1:4] = [s * 2 for s in paths.SPACING]
        nib.save(img, os.path.join(args.out, f"disp_{sid}_00_{sid}_01.nii.gz"))
        print(f"{sid} refined", flush=True)


if __name__ == "__main__":
    main()
