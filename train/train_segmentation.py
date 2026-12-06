"""Train a 117-class CT organ segmentation network (MONAI SegResNet, patch-based) on the challenge
CT labels (labelsTr). Its predictions drive the label-driven refinement (inference/refine.py).
--exclude-holdout leaves the 16 held-out subjects out of training (used for both BioReg models).

    python train/train_segmentation.py --exclude-holdout --init-filters 48 --batch 1 --lr 2e-4 --epochs 200 --out outputs/seg_xl
    python train/train_segmentation.py --exclude-holdout --init-filters 32 --batch 1 --lr 3e-4 --epochs 200 --out outputs/seg_big

The checkpoint is written to <out>/seg.pth (released as seg_xl.pth and seg_big.pth).
"""
import argparse
import glob
import os
import sys

import torch
from monai.data import CacheDataset, DataLoader, Dataset
from monai.losses import DiceCELoss, GeneralizedDiceFocalLoss, GeneralizedDiceLoss
from monai.networks.nets import SegResNet
from monai.transforms import (Compose, EnsureChannelFirstd, EnsureTyped, LoadImaged, Orientationd,
                              Rand3DElasticd, RandAdjustContrastd, RandAffined, RandCropByPosNegLabeld,
                              RandFlipd, RandGaussianNoised, RandGaussianSmoothd, RandRotate90d,
                              RandScaleIntensityd, RandShiftIntensityd, ScaleIntensityRanged)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bioreg import paths                  # noqa: E402
from bioreg.data import subject_split     # noqa: E402

REF = paths.DATA
JSON = paths.DATASET_JSON
NCLASS = 118  # 0..117


def build_items(exclude_holdout):
    holed = set()
    if exclude_holdout:
        _, val = subject_split(JSON, 16)
        holed = set(val)
    items = []
    for lab in sorted(glob.glob(os.path.join(REF, "labelsTr", "*_0000_*.nii.gz"))):
        base = os.path.basename(lab)
        subj = "_".join(base.split("_")[:2])
        if subj in holed:
            continue
        img = os.path.join(REF, "imagesTr", base)
        if os.path.exists(img):
            items.append({"image": img, "label": lab})
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude-holdout", action="store_true")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--gpus", default="", help="comma-separated GPU ids for multi-GPU DataParallel, e.g. 6,3")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--init-filters", type=int, default=24)
    ap.add_argument("--cache-rate", type=float, default=0.0)
    ap.add_argument("--patch", type=int, default=128)
    ap.add_argument("--out", default=os.path.join(paths.OUTPUTS, "seg"))
    ap.add_argument("--resume", default="")
    ap.add_argument("--loss", default="dicece", choices=["dicece", "gdl", "gdfocal"])
    ap.add_argument("--strong-aug", action="store_true", help="add elastic/affine/contrast/smooth augmentation")
    args = ap.parse_args()
    # respect CUDA_VISIBLE_DEVICES / CUDA_DEVICE_ORDER already set by the shell (must be set before
    # torch/monai import CUDA). Only override if the shell did not set it.
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        gpu_ids = [int(g) for g in args.gpus.split(",")] if args.gpus else [args.gpu]
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpu_ids)
    ngpu = torch.cuda.device_count()
    print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} -> {ngpu} visible GPU(s)", flush=True)
    dev = "cuda"
    os.makedirs(args.out, exist_ok=True)
    items = build_items(args.exclude_holdout)
    print(f"training items: {len(items)} (exclude_holdout={args.exclude_holdout})", flush=True)

    P = args.patch
    _tf = [
        LoadImaged(keys=["image", "label"]), EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        ScaleIntensityRanged(keys=["image"], a_min=-1000, a_max=1000, b_min=0.0, b_max=1.0, clip=True),
        RandCropByPosNegLabeld(keys=["image", "label"], label_key="label", spatial_size=(P, P, P),
                               pos=2, neg=1, num_samples=2),
        RandFlipd(keys=["image", "label"], prob=0.4, spatial_axis=0),
        RandFlipd(keys=["image", "label"], prob=0.4, spatial_axis=1),
        RandRotate90d(keys=["image", "label"], prob=0.3, max_k=1, spatial_axes=(0, 1))]
    if args.strong_aug:
        _tf += [
            RandAffined(keys=["image", "label"], prob=0.3, rotate_range=(0.26, 0.26, 0.26),
                        scale_range=(0.15, 0.15, 0.15), mode=("bilinear", "nearest"), padding_mode="border"),
            Rand3DElasticd(keys=["image", "label"], prob=0.25, sigma_range=(5, 8), magnitude_range=(50, 120),
                           mode=("bilinear", "nearest"), padding_mode="border"),
            RandGaussianSmoothd(keys=["image"], prob=0.2),
            RandAdjustContrastd(keys=["image"], prob=0.3, gamma=(0.7, 1.5))]
    _tf += [
        RandShiftIntensityd(keys=["image"], offsets=0.08, prob=0.4),
        RandScaleIntensityd(keys=["image"], factors=0.15, prob=0.4),
        RandGaussianNoised(keys=["image"], prob=0.2, std=0.02),
        EnsureTyped(keys=["image", "label"])]
    train_tf = Compose(_tf)
    ds = (CacheDataset(items, train_tf, cache_rate=args.cache_rate, num_workers=args.workers)
          if args.cache_rate > 0 else Dataset(items, train_tf))
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                        pin_memory=True, drop_last=True, persistent_workers=True)

    net = SegResNet(spatial_dims=3, in_channels=1, out_channels=NCLASS, init_filters=args.init_filters,
                    blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1)).to(dev)
    if args.resume and os.path.exists(args.resume):
        net.load_state_dict(torch.load(args.resume, map_location=dev)); print("resumed", args.resume, flush=True)
    if ngpu > 1:
        net = torch.nn.DataParallel(net, device_ids=list(range(ngpu)))
        print(f"DataParallel across {ngpu} GPUs (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})", flush=True)
    if args.loss == "gdfocal":      # inverse-volume weighting upweights small organs (the agreement bottleneck)
        loss_fn = GeneralizedDiceFocalLoss(to_onehot_y=True, softmax=True)
    elif args.loss == "gdl":
        loss_fn = GeneralizedDiceLoss(to_onehot_y=True, softmax=True)
    else:
        loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
    print(f"loss = {args.loss}", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler()

    for ep in range(args.epochs):
        net.train(); tot = 0.0; n = 0
        for batch in loader:
            x = batch["image"].to(dev); y = batch["label"].to(dev)
            opt.zero_grad()
            with torch.cuda.amp.autocast():
                out = net(x); loss = loss_fn(out, y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item(); n += 1
        sched.step()
        print(f"epoch {ep+1}/{args.epochs} loss {tot/max(n,1):.4f} lr {sched.get_last_lr()[0]:.2e}", flush=True)
        if (ep + 1) % 10 == 0 or ep + 1 == args.epochs:
            sd = (net.module if hasattr(net, "module") else net).state_dict()
            torch.save(sd, os.path.join(args.out, "seg.pth"))
            print(f"  saved checkpoint @ epoch {ep+1}", flush=True)
    sd = (net.module if hasattr(net, "module") else net).state_dict()
    torch.save(sd, os.path.join(args.out, "seg.pth"))
    print("SEG_TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
