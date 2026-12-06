"""Rigid -> SITReg inference with one network (one ensemble member) on a set of pairs.

Per pair: ANTs rigid transform A (moving -> fixed) -> warp the moving CT by A -> SITReg on the
rigidly aligned pair gives the residual D -> compose total(x) = D(x) + A(x + D(x)) -> downsample
x0.5 to the half-resolution field (3, 96, 96, 144) -> <out-dir>/predictions/disp_<id>_00_<id>_01.nii.gz.

    python inference/sitreg_cascade.py --checkpoint weights/sitreg_vp1_nh.pth.tar --out-dir outputs/cascade_vp1_nh

Defaults run on the held-out pairs (outputs/holdout16.json, from train/make_split.py).
"""
import argparse
import os
import sys

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bioreg import paths                                                       # noqa: E402
from bioreg.data import ct_window_normalize, enumerate_paired, resolve         # noqa: E402
from bioreg.rigid import rigid_displacement                                    # noqa: E402
from bioreg.sitreg import INPUT_SHAPE, create_sitreg, forward_flow            # noqa: E402
from MIR.models import SpatialTransformer                                      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ref-dir", default=paths.DATA)
    ap.add_argument("--dataset-json", default=paths.HOLDOUT_JSON)
    ap.add_argument("--split", default="validation_paired")
    ap.add_argument("--ants-transform", default="Rigid", choices=["Rigid", "Affine"],
                    help="initial transform (BioReg uses Rigid)")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pred_dir = os.path.join(args.out_dir, "predictions")
    os.makedirs(pred_dir, exist_ok=True)
    model = create_sitreg(INPUT_SHAPE, device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device)["state_dict"])
    model.eval()
    ST = SpatialTransformer(INPUT_SHAPE, "bilinear").to(device)

    pairs = enumerate_paired(args.dataset_json, args.split)
    print(f"{len(pairs)} pairs", flush=True)
    for i, p in enumerate(pairs):
        sid = p["subject"].split("_")[-1]
        fraw = nib.load(resolve(args.ref_dir, p["fixed_ct"])).get_fdata().astype(np.float32)
        mraw = nib.load(resolve(args.ref_dir, p["moving_ct"])).get_fdata().astype(np.float32)
        aff = rigid_displacement(fraw, mraw, args.ants_transform)          # (192, 192, 288, 3)
        aff_t = torch.from_numpy(np.moveaxis(aff, -1, 0))[None].float().to(device)
        moving_aff = ST(torch.from_numpy(ct_window_normalize(mraw))[None, None].to(device), aff_t)
        fixed = torch.from_numpy(ct_window_normalize(fraw))[None, None].to(device)
        with torch.no_grad():
            D = forward_flow(model, moving_aff, fixed)                      # residual (1, 3, ...)
            total = D + ST(aff_t, D, padding_mode="border")                 # D(x) + A(x + D(x))
            half = F.interpolate(total, scale_factor=0.5, mode="trilinear", align_corners=False)
        arr = half.squeeze(0).cpu().numpy().astype(np.float32)
        img = nib.Nifti1Image(arr, np.eye(4))
        img.header["pixdim"][1:4] = [s * 2 for s in paths.SPACING]
        nib.save(img, os.path.join(pred_dir, f"disp_{sid}_00_{sid}_01.nii.gz"))
        print(f"[{i + 1}/{len(pairs)}] {p['subject']} |disp| mean {np.abs(arr).mean():.3f} "
              f"max {np.abs(arr).max():.3f}", flush=True)


if __name__ == "__main__":
    main()
