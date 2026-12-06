"""Predict 117-class CT organ labels for the held-out subjects with a trained SegResNet.

Writes <out>/<id>_00.nii and <id>_01.nii, the layout read by fuse_labels.py and refine.py.

    python inference/segment.py --ckpt weights/seg_xl.pth  --init-filters 48 --out outputs/labels_segxl
    python inference/segment.py --ckpt weights/seg_big.pth --init-filters 32 --out outputs/labels_segbig
"""
import argparse
import os
import sys

import nibabel as nib
import numpy as np
import torch
from monai.inferers import sliding_window_inference
from monai.networks.nets import SegResNet

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bioreg import paths                  # noqa: E402
from bioreg.data import subject_split     # noqa: E402

NCLASS = 118


def norm_ct(a):
    a = np.clip(a, -1000, 1000)
    return ((a + 1000.0) / 2000.0).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init-filters", type=int, required=True, help="48 for seg_xl, 32 for seg_big")
    ap.add_argument("--patch", type=int, default=128)
    ap.add_argument("--eval-gt", action="store_true", help="also report mean Dice against the reference labels")
    args = ap.parse_args()
    dev = "cuda"
    os.makedirs(args.out, exist_ok=True)
    net = SegResNet(spatial_dims=3, in_channels=1, out_channels=NCLASS, init_filters=args.init_filters,
                    blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1)).to(dev)
    net.load_state_dict(torch.load(args.ckpt, map_location=dev))
    net.eval()

    _, held_out = subject_split(paths.DATASET_JSON, 16)
    agree = []
    for sid in sorted(s.split("_")[-1] for s in held_out):
        for tp in ("00", "01"):
            ct_p = os.path.join(paths.DATA, "imagesTr", f"PSMARegPSMA_{sid}_0000_{tp}.nii.gz")
            if not os.path.exists(ct_p):
                continue
            nii = nib.load(ct_p)
            x = torch.from_numpy(norm_ct(nii.get_fdata()))[None, None].to(dev)
            with torch.no_grad(), torch.cuda.amp.autocast():
                logits = sliding_window_inference(x, (args.patch,) * 3, 4, net, overlap=0.5, mode="gaussian")
            pred = logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
            nib.save(nib.Nifti1Image(pred, nii.affine, nii.header), os.path.join(args.out, f"{sid}_{tp}.nii"))
            if args.eval_gt:
                gt = nib.load(os.path.join(paths.DATA, "labelsTr", f"PSMARegPSMA_{sid}_0000_{tp}.nii.gz"))
                gt = gt.get_fdata().astype(int)
                ds = []
                for lab in sorted(set(np.unique(gt)) - {0}):
                    a, b = gt == lab, pred == lab
                    if a.sum() + b.sum() > 0:
                        ds.append(2 * (a & b).sum() / (a.sum() + b.sum()))
                if ds:
                    agree.append(np.mean(ds))
        print(f"{sid} done", flush=True)
    if agree:
        print(f"mean Dice against the reference labels: {np.mean(agree):.4f}", flush=True)


if __name__ == "__main__":
    main()
