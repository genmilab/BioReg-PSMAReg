"""Cache the rigidly pre-aligned training pairs used to fine-tune the SITReg ensemble members.

For every paired training follow-up: ANTs rigid transform (moving -> fixed), then warp the
window-normalised moving CT (bilinear) and its organ labels (nearest) into the fixed space and
save them to outputs/prealigned_cache/<subject>__<moving>.npz. Fine-tuning on these pairs makes
each network a residual model of what remains after the rigid step, which is how it is used at
inference.

    python train/prealign.py
"""
import os
import sys

import nibabel as nib
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bioreg import paths                                                  # noqa: E402
from bioreg.data import ct_window_normalize, enumerate_paired, resolve    # noqa: E402
from bioreg.rigid import rigid_displacement                               # noqa: E402
from MIR.models import SpatialTransformer                                 # noqa: E402

CACHE = os.path.join(paths.OUTPUTS, "prealigned_cache")


def main():
    os.makedirs(CACHE, exist_ok=True)
    dev = "cuda"
    ST = SpatialTransformer(paths.INPUT_SHAPE, "bilinear").to(dev)
    STnn = SpatialTransformer(paths.INPUT_SHAPE, "nearest").to(dev)
    pairs = enumerate_paired(paths.DATASET_JSON, "training_paired")
    print(f"{len(pairs)} training pairs to prealign", flush=True)
    for i, p in enumerate(pairs):
        key = f"{p['subject']}__{os.path.basename(p['moving_ct']).replace('.nii.gz', '')}"
        out = os.path.join(CACHE, key + ".npz")
        if os.path.exists(out):
            continue
        fraw = nib.load(resolve(paths.DATA, p["fixed_ct"])).get_fdata().astype(np.float32)
        mraw = nib.load(resolve(paths.DATA, p["moving_ct"])).get_fdata().astype(np.float32)
        aff = rigid_displacement(fraw, mraw, "Rigid")                   # (192, 192, 288, 3) voxels
        aff_t = torch.from_numpy(np.moveaxis(aff, -1, 0))[None].float().to(dev)
        mnorm = torch.from_numpy(ct_window_normalize(mraw))[None, None].to(dev)
        pm_ct = ST(mnorm, aff_t).clamp_(0, 1).squeeze().cpu().numpy().astype(np.float32)
        if p["moving_lab"]:
            mlab = torch.from_numpy(nib.load(resolve(paths.DATA, p["moving_lab"])).get_fdata()
                                    .astype(np.float32))[None, None].to(dev)
            pm_lab = STnn(mlab, aff_t).squeeze().cpu().numpy().astype(np.int16)
        else:
            pm_lab = np.array([])
        np.savez_compressed(out, moving_ct=pm_ct, moving_lab=pm_lab,
                            fixed_ct_rel=p["fixed_ct"], fixed_lab_rel=p["fixed_lab"] or "")
        if (i + 1) % 20 == 0:
            print(f"[{i + 1}/{len(pairs)}] {p['subject']}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
