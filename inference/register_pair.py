"""BioReg for one image pair (the entry point of the test-phase container).

    python inference/register_pair.py <fixed_ct> <fixed_pet> <moving_ct> <moving_pet> <output_disp>

ANTs rigid -> weighted average of the five SITReg members (members.json) -> label-driven
ConvexAdam residual with lesion freezing -> compose -> half-resolution round-trip U(D(phi)) ->
full-resolution (3, 192, 192, 288) float32 voxel displacement (moving -> fixed).

Weights are read from BIOREG_WEIGHTS (default: weights/). To fit the challenge's time budget this
pipeline segments the CTs with SegResNet-xl only (not the three-model vote used for the held-out
results) and freezes the residual where fixed PET > 10, dilated by 3 voxels, without excluding
physiological organs.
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from bioreg import paths                                        # noqa: E402
from bioreg.data import ct_window_normalize                     # noqa: E402
from bioreg.rigid import compose_fields, rigid_displacement     # noqa: E402
from bioreg.sitreg import create_sitreg, forward_flow           # noqa: E402
from MIR.models import SpatialTransformer                       # noqa: E402

INPUT_SHAPE = paths.INPUT_SHAPE


def segment_ct(ct_path, device):
    """117-class organ labels from SegResNet-xl (init_filters 48), as float32 (192, 192, 288)."""
    from monai.inferers import sliding_window_inference
    from monai.networks.nets import SegResNet
    net = SegResNet(spatial_dims=3, in_channels=1, out_channels=118, init_filters=48,
                    blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1)).to(device)
    net.load_state_dict(torch.load(os.path.join(paths.WEIGHTS, "seg_xl.pth"), map_location=device))
    net.eval()
    a = nib.load(ct_path).get_fdata()
    a = np.clip(a, -1000, 1000)
    a = ((a + 1000.0) / 2000.0).astype(np.float32)
    x = torch.from_numpy(a)[None, None].to(device)
    with torch.no_grad(), torch.cuda.amp.autocast():
        logits = sliding_window_inference(x, (128,) * 3, 4, net, overlap=0.25, mode="gaussian")
    return logits.argmax(1)[0].cpu().numpy().astype(np.uint8).astype(np.float32)


def refine(total_sum, fixed_ct, moving_ct, fixed_pet, device):
    """Label-driven ConvexAdam refinement with lesion freezing (settings of inference/refine.py):
    phi(x) = x + r(x) + u_ens(x + r(x)), with r set to zero inside dilated high-uptake PET foci."""
    from MIR.models.convexAdam.convex_adam_nnUNet import convex_adam
    fx_lab = segment_ct(fixed_ct, device)
    mv_lab = segment_ct(moving_ct, device)
    STn = SpatialTransformer(INPUT_SHAPE, "nearest").to(device)
    mv_t = torch.from_numpy(mv_lab)[None, None].to(device)
    mv_warp = STn(mv_t, total_sum, padding_mode="border")[0, 0].cpu().numpy()   # moving labels -> fixed space
    R = convex_adam(torch.from_numpy(fx_lab).float(), torch.from_numpy(mv_warp).float(),
                    lambda_weight=0.75, grid_sp=6, disp_hw=5, selected_niter=150,
                    selected_smooth=0, grid_sp_adam=2, ic=True, save_disp=False)  # (1, 3, 192, 192, 288)
    R_cl = np.moveaxis(R[0].detach().cpu().numpy().astype(np.float32), 0, -1)     # (192, 192, 288, 3)
    try:
        les = nib.load(fixed_pet).get_fdata() > 10.0
        if les.sum() > 0:
            les = binary_dilation(les, iterations=3)
            R_cl = R_cl * (1.0 - les[..., None].astype(np.float32))
    except Exception as e:
        print(f"  (lesion freezing skipped: {type(e).__name__})", flush=True)
    tot_np = np.moveaxis(total_sum[0].detach().cpu().numpy(), 0, -1)              # (192, 192, 288, 3)
    return torch.from_numpy(compose_fields(R_cl, tot_np))[None].to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixed_ct")
    ap.add_argument("fixed_pet")
    ap.add_argument("moving_ct")
    ap.add_argument("moving_pet")
    ap.add_argument("output_disp")
    ap.add_argument("--members", default=os.path.join(HERE, "members.json"))
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ST = SpatialTransformer(INPUT_SHAPE, "bilinear").to(device)
    members = json.load(open(args.members))
    W = np.array([m["weight"] for m in members], dtype=np.float32)
    W = W / W.sum()

    ref_nii = nib.load(args.fixed_ct)
    fraw = ref_nii.get_fdata().astype(np.float32)
    mraw = nib.load(args.moving_ct).get_fdata().astype(np.float32)
    aff = rigid_displacement(fraw, mraw, "Rigid")
    aff_t = torch.from_numpy(np.moveaxis(aff, -1, 0))[None].float().to(device)
    fnorm = torch.from_numpy(ct_window_normalize(fraw))[None, None].to(device)
    mnorm = torch.from_numpy(ct_window_normalize(mraw))[None, None].to(device)
    moving_aff_ct = ST(mnorm, aff_t)

    total_sum = torch.zeros(1, 3, *INPUT_SHAPE, device=device)
    for m, w in zip(members, W):
        net = create_sitreg(INPUT_SHAPE, device)
        net.load_state_dict(torch.load(os.path.join(paths.WEIGHTS, m["file"]), map_location=device)["state_dict"])
        net.eval()
        with torch.no_grad():
            D = forward_flow(net, moving_aff_ct, fnorm)
            total_sum += w * (D + ST(aff_t, D, padding_mode="border"))   # D(x) + A(x + D(x))
        del net
        torch.cuda.empty_cache()

    try:
        total_sum = refine(total_sum, args.fixed_ct, args.moving_ct, args.fixed_pet, device)
    except Exception as e:
        print(f"WARNING refinement skipped ({type(e).__name__}: {e}); using the ensemble field", flush=True)
    torch.cuda.empty_cache()

    with torch.no_grad():   # half-resolution round-trip U(D(phi)), the scorer's smoothing
        half = F.interpolate(total_sum, scale_factor=0.5, mode="trilinear", align_corners=False)
        total_sum = F.interpolate(half, scale_factor=2, mode="trilinear", align_corners=False)
    arr = total_sum.squeeze(0).cpu().numpy().astype(np.float32)        # (3, 192, 192, 288)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_disp)), exist_ok=True)
    nib.save(nib.Nifti1Image(arr, ref_nii.affine, ref_nii.header), args.output_disp)
    print(f"saved {args.output_disp} shape {arr.shape} |disp| max {np.abs(arr).max():.2f}", flush=True)


if __name__ == "__main__":
    main()
