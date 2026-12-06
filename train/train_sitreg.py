"""Train one SITReg ensemble member of BioReg.

Two phases (either can be skipped with --pre-epochs / --ft-epochs 0):
  1. Pre-training on unpaired CT with random synthetic deformations.
  2. Fine-tuning on rigidly pre-aligned baseline/follow-up CT pairs (--prealigned), i.e. the
     network learns the residual deformation that follows the rigid ANTs initialisation.

The network sees the CT pair only; PET enters through the lesion mask used by the
volume-preservation term (set PSMA_LESION_MASK=1, see bioreg.data.PrealignedDataset).

Loss = w_sim * MIND-SSC + w_impact * IMPACT + w_dice * organ Dice
     + w_reg * CT-stiffness-weighted diffusion        (bone stiffer than soft tissue)
     + w_volpres * L_vp  (mean |det J - 1| inside the dilated fixed PET-lesion mask)
     + w_incomp * stiffness-weighted ||div u||^2
--halfres-aware replaces the predicted field u by U(D(u)), the scorer's x0.5 / x2 round-trip,
before warping and computing the loss (resolution-matched training).

Model selection: mean organ Dice on the 16 held-out paired subjects (bioreg.data.subject_split).
The ensemble members are trained through scripts/train_member.sh.
"""
import argparse
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bioreg import paths                                                               # noqa: E402
from bioreg.data import PairedCTDataset, PrealignedDataset, UnpairedSynthDataset, subject_split  # noqa: E402
from bioreg.losses import PSMARegLoss                                                  # noqa: E402
from bioreg.sitreg import INPUT_SHAPE, create_sitreg, forward_flow                     # noqa: E402
from MIR.models import SpatialTransformer                                              # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


@torch.no_grad()
def validate(model, loader, ST_nn, device, eval_labels):
    model.eval()
    dices = []
    for b in loader:
        moving = b["moving_ct"].to(device).float()
        fixed = b["fixed_ct"].to(device).float()
        flow = forward_flow(model, moving, fixed)
        wl = ST_nn(b["moving_lab"].to(device).float(), flow).long()
        fl = b["fixed_lab"].to(device).long()
        per = []
        for c in eval_labels:
            a = (wl == c); bb = (fl == c)
            inter = (a & bb).sum().float()
            denom = a.sum().float() + bb.sum().float()
            if denom > 0:
                per.append((2 * inter / denom).item())
        if per:
            dices.append(float(np.mean(per)))
    return float(np.mean(dices)) if dices else 0.0


def _halfres_roundtrip(flow):
    """U(D(u)): downsample the flow x0.5, then upsample x2 with no value rescaling -- exactly what
    the half-resolution submission format and the official scorer do to a predicted field."""
    lr = F.interpolate(flow, scale_factor=0.5, mode="trilinear", align_corners=False)
    return F.interpolate(lr, scale_factor=2, mode="trilinear", align_corners=False)


def train_one_epoch(model, loader, opt, loss_fn, ST, ST_nn, device, stiffness=True,
                    symmetric=False, max_steps=None, halfres_aware=False):
    model.train()
    meters = {"total": [], "sim": [], "dice": [], "reg": []}
    for step, b in enumerate(loader):
        if max_steps is not None and step >= max_steps:
            break
        moving = b["moving_ct"].to(device).float()
        fixed = b["fixed_ct"].to(device).float()
        mlab = b["moving_lab"].to(device) if b.get("has_lab", [False])[0] else None
        flab = b["fixed_lab"].to(device) if b.get("has_lab", [False])[0] else None
        stiff = b["fixed_stiff"].to(device).float() if stiffness else None
        lesm = b["lesion_mask"].to(device).float() if "lesion_mask" in b else None

        # moving -> fixed (the submission direction), CT-guided stiffness
        flow = forward_flow(model, moving, fixed)
        if halfres_aware:
            flow = _halfres_roundtrip(flow)   # optimise the field that is actually scored
        warped = ST(moving, flow)
        total, logs = loss_fn(warped, fixed, flow, ST, moving_lab=mlab, fixed_lab=flab,
                              stiff=stiff, lesion_mask=lesm)

        if symmetric:
            flow2 = forward_flow(model, fixed, moving)
            if halfres_aware:
                flow2 = _halfres_roundtrip(flow2)
            warped2 = ST(fixed, flow2)
            total2, _ = loss_fn(warped2, moving, flow2, ST, moving_lab=flab, fixed_lab=mlab, stiff=None)
            total = total + total2

        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step()
        meters["total"].append(float(total)); meters["sim"].append(logs["sim"])
        meters["dice"].append(logs["dice"]); meters["reg"].append(logs["reg"])
    return {k: float(np.mean(v)) for k, v in meters.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-dir", default=paths.DATA)
    ap.add_argument("--dataset-json", default=paths.DATASET_JSON)
    ap.add_argument("--out-dir", default=os.path.join(paths.OUTPUTS, "sitreg"))
    ap.add_argument("--pre-epochs", type=int, default=4)
    ap.add_argument("--ft-epochs", type=int, default=12)
    ap.add_argument("--pre-steps", type=int, default=120, help="max synth steps per pretrain epoch")
    ap.add_argument("--ft-steps", type=int, default=None, help="max steps per finetune epoch (None=all)")
    ap.add_argument("--anderson-iters", type=int, default=16)
    ap.add_argument("--symmetric", action="store_true", help="train both directions (2x cost; SITReg is inverse-consistent by construction)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--w-sim", type=float, default=1.0)
    ap.add_argument("--w-dice", type=float, default=1.0)
    ap.add_argument("--w-reg", type=float, default=1.0)
    ap.add_argument("--w-impact", type=float, default=0.0, help="IMPACT semantic loss weight")
    ap.add_argument("--impact-model", default="TS/M258.pt", help="IMPACT feature extractor (TotalSegmentator features)")
    ap.add_argument("--dice-K", type=int, default=14, help="organ classes sampled per step for the Dice term")
    ap.add_argument("--aug-shift", type=int, default=0, help="max random rigid voxel jitter on moving (0=off)")
    ap.add_argument("--aug-intensity", action="store_true", help="random gamma/scale/shift/noise on moving CT")
    ap.add_argument("--halfres-aware", action="store_true", help="resolution-matched training: U(D(u)) inside the loss")
    ap.add_argument("--w-volpres", type=float, default=0.0, help="L_vp: |det J - 1| inside the dilated PET-lesion mask")
    ap.add_argument("--w-incomp", type=float, default=0.0, help="stiffness-weighted incompressibility ||div u||^2")
    ap.add_argument("--num-classes", type=int, default=118)
    ap.add_argument("--val-n", type=int, default=16)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--prealigned", action="store_true", help="fine-tune on the rigidly pre-aligned cache (residual model)")
    ap.add_argument("--cache-dir", default=os.path.join(paths.OUTPUTS, "prealigned_cache"))
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda"
    torch.manual_seed(0); np.random.seed(0); random.seed(0)

    model = create_sitreg(INPUT_SHAPE, device, anderson_iters=args.anderson_iters)
    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location=device)["state_dict"])
        print(f"resumed from {args.resume}", flush=True)

    ST = SpatialTransformer(INPUT_SHAPE, mode="bilinear").to(device)
    ST_nn = SpatialTransformer(INPUT_SHAPE, mode="nearest").to(device)
    loss_fn = PSMARegLoss(num_classes=args.num_classes, w_sim=args.w_sim,
                          w_dice=args.w_dice, w_reg=args.w_reg, dice_K=args.dice_K,
                          w_impact=args.w_impact, impact_model=args.impact_model,
                          w_incomp=args.w_incomp, w_volpres=args.w_volpres)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0, amsgrad=True, foreach=False)

    train_subs, val_subs = subject_split(args.dataset_json, args.val_n)
    # representative TotalSegmentator organ labels for the model-selection Dice
    eval_labels = [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 20, 21, 30, 40, 50, 60]

    if args.prealigned:
        val_ds = PrealignedDataset(args.ref_dir, args.cache_dir, subjects=val_subs)
    else:
        val_ds = PairedCTDataset(args.ref_dir, args.dataset_json, "training_paired",
                                 with_labels=True, subjects=val_subs)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=args.workers, pin_memory=True)

    best = -1.0
    def save(tag, dsc):
        path = os.path.join(args.out_dir, f"{tag}.pth.tar")
        torch.save({"state_dict": model.state_dict(), "val_dsc": dsc}, path)
        return path

    # ---- Phase 1: synthetic-deformation pretraining ----
    if args.pre_epochs > 0:
        pre_ds = UnpairedSynthDataset(args.ref_dir, args.dataset_json,
                                      split_keys=("training_unpaired", "training_paired"), max_disp=12.0)
        pre_loader = DataLoader(pre_ds, batch_size=1, shuffle=True, num_workers=args.workers, pin_memory=True)
        print(f"[pretrain] {len(pre_ds)} synth samples", flush=True)
        for ep in range(args.pre_epochs):
            t = time.time()
            for g in opt.param_groups:
                g["lr"] = round(args.lr * (1 - ep / max(1, args.pre_epochs)) ** 0.9, 8)
            m = train_one_epoch(model, pre_loader, opt, loss_fn, ST, ST_nn, device,
                                stiffness=True, symmetric=args.symmetric, max_steps=args.pre_steps,
                                halfres_aware=args.halfres_aware)
            dsc = validate(model, val_loader, ST_nn, device, eval_labels)
            print(f"[pre {ep+1}/{args.pre_epochs}] loss {m['total']:.4f} sim {m['sim']:.4f} "
                  f"dice {m['dice']:.4f} reg {m['reg']:.4f} | valDSC {dsc:.4f} | {time.time()-t:.0f}s", flush=True)
            if dsc > best:
                best = dsc; save("best", dsc)
        save("pretrained", dsc)

    # ---- Phase 2: paired finetuning ----
    if args.ft_epochs > 0:
        if args.prealigned:
            ft_ds = PrealignedDataset(args.ref_dir, args.cache_dir, subjects=train_subs,
                                      aug_shift=args.aug_shift, aug_intensity=args.aug_intensity)
        else:
            ft_ds = PairedCTDataset(args.ref_dir, args.dataset_json, "training_paired",
                                    with_labels=True, subjects=train_subs)
        ft_loader = DataLoader(ft_ds, batch_size=1, shuffle=True, num_workers=args.workers, pin_memory=True)
        print(f"[finetune] {len(ft_ds)} real pairs (train subjects={len(train_subs)})", flush=True)
        for ep in range(args.ft_epochs):
            t = time.time()
            for g in opt.param_groups:
                g["lr"] = round(args.lr * (1 - ep / max(1, args.ft_epochs)) ** 0.9, 8)
            m = train_one_epoch(model, ft_loader, opt, loss_fn, ST, ST_nn, device,
                                stiffness=True, symmetric=args.symmetric, max_steps=args.ft_steps,
                                halfres_aware=args.halfres_aware)
            dsc = validate(model, val_loader, ST_nn, device, eval_labels)
            print(f"[ft {ep+1}/{args.ft_epochs}] loss {m['total']:.4f} sim {m['sim']:.4f} "
                  f"dice {m['dice']:.4f} reg {m['reg']:.4f} | valDSC {dsc:.4f} | {time.time()-t:.0f}s", flush=True)
            if dsc > best:
                best = dsc; p = save("best", dsc)
                print(f"  new best valDSC {dsc:.4f} -> {p}", flush=True)
        save("final", dsc)
    print(f"DONE. best valDSC={best:.4f}", flush=True)


if __name__ == "__main__":
    main()
